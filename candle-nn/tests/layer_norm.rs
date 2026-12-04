#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use anyhow::Result;
use candle::{test_utils, Device, Tensor};
use candle_nn::{LayerNorm, Module};

#[test]
fn layer_norm() -> Result<()> {
    let device = &Device::Cpu;
    let w = Tensor::new(&[3f32], device)?;
    let b = Tensor::new(&[0.5f32], device)?;
    let ln2 = LayerNorm::new(Tensor::cat(&[&w, &w], 0)?, Tensor::cat(&[&b, &b], 0)?, 1e-8);
    let ln3 = LayerNorm::new(
        Tensor::cat(&[&w, &w, &w], 0)?,
        Tensor::cat(&[&b, &b, &b], 0)?,
        1e-8,
    );
    let ln = LayerNorm::new(w, b, 1e-8);
    assert_eq!(ln.eps(), 1e-8);
    assert!(ln.remove_mean());

    let two = Tensor::new(&[[[2f32]]], device)?;
    let res = ln.forward(&two)?.flatten_all()?;
    assert_eq!(res.to_vec1::<f32>()?, [0.5f32]);

    let inp = Tensor::new(&[[[4f32, 0f32]]], device)?;
    let res = ln2.forward(&inp)?;
    assert_eq!(res.to_vec3::<f32>()?, [[[3.5f32, -2.5]]]);

    let inp = Tensor::new(&[[[1f32, 2., 3.], [4., 5., 6.], [9., 8., 7.]]], device)?;
    let res = ln3.forward(&inp)?;
    assert_eq!(
        test_utils::to_vec3_round(&res, 4)?,
        [[
            [-3.1742, 0.5, 4.1742],
            [-3.1742, 0.5, 4.1742],
            [4.1742, 0.5, -3.1742]
        ]]
    );
    let mean = (res.sum_keepdim(2)? / 3.0)?;
    // The average value should be `b`.
    assert_eq!(
        test_utils::to_vec3_round(&mean, 4)?,
        [[[0.5], [0.5], [0.5]]]
    );
    let std = (res.broadcast_sub(&mean)?.sqr()?.sum_keepdim(2)?.sqrt()? / 3.0)?;
    // The standard deviation should be sqrt(`w`).
    assert_eq!(
        test_utils::to_vec3_round(&std, 4)?,
        [[[1.7321], [1.7321], [1.7321]]]
    );

    // Verify that rms_norm sets remove_mean to false.
    let rms = LayerNorm::rms_norm(Tensor::new(&[1f32], device)?, 1e-5);
    assert_eq!(rms.eps(), 1e-5);
    assert!(!rms.remove_mean());

    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn layernorm_cuda_shifted_variance_no_cancellation() -> Result<()> {
    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    let (rows, cols) = (4usize, 768usize);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| 1000.0 + ((i as f32) * 0.173).sin() * 0.5)
        .collect();
    let alpha_v: Vec<f32> = (0..cols).map(|i| 1.0 + ((i % 7) as f32) * 0.05).collect();
    let beta_v: Vec<f32> = (0..cols).map(|i| ((i % 5) as f32 - 2.0) * 0.02).collect();

    let x_cpu = Tensor::from_vec(data, (rows, cols), &Device::Cpu)?;
    let a_cpu = Tensor::from_vec(alpha_v, cols, &Device::Cpu)?;
    let b_cpu = Tensor::from_vec(beta_v, cols, &Device::Cpu)?;

    let x64 = x_cpu.to_dtype(candle::DType::F64)?;
    let mean64 = x64.mean_keepdim(candle::D::Minus1)?;
    let centered64 = x64.broadcast_sub(&mean64)?;
    let var64 = centered64.sqr()?.mean_keepdim(candle::D::Minus1)?;
    let want = centered64
        .broadcast_div(&(var64 + 1e-5)?.sqrt()?)?
        .to_dtype(candle::DType::F32)?
        .broadcast_mul(&a_cpu)?
        .broadcast_add(&b_cpu)?;

    let ln_gpu = LayerNorm::new(a_cpu.to_device(&dev)?, b_cpu.to_device(&dev)?, 1e-5);
    let got = ln_gpu.forward(&x_cpu.to_device(&dev)?)?.to_device(&Device::Cpu)?;
    let max_err = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
    println!("CUDA 2-pass LayerNorm F32 vs F64 oracle max_abs_err={max_err:.3e}");
    assert!(
        max_err <= 2e-6,
        "CUDA 2-pass LayerNorm F32 max_abs_err={max_err} > 2e-6"
    );

    for dt in [candle::DType::BF16, candle::DType::F16] {
        let xd = x_cpu.to_dtype(dt)?;
        let ad = a_cpu.to_dtype(dt)?;
        let bd = b_cpu.to_dtype(dt)?;
        let want_d = LayerNorm::new(ad.clone(), bd.clone(), 1e-5)
            .forward(&xd)?
            .to_dtype(candle::DType::F32)?;
        let got_d = LayerNorm::new(ad.to_device(&dev)?, bd.to_device(&dev)?, 1e-5)
            .forward(&xd.to_device(&dev)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(candle::DType::F32)?;
        let err_d = (&got_d - &want_d)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let tol = if dt == candle::DType::F16 { 5e-3 } else { 2e-2 };
        assert!(err_d < tol, "CUDA 2-pass LayerNorm {dt:?} err={err_d} >= {tol}");
    }
    Ok(())
}
