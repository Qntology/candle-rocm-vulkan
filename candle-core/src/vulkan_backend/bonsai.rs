//! Native Vulkan compute shaders for Ternary Bonsai (`Q2_0_G128` + signed Block-128 FWHT).

use super::shaders::{grid_2d, kernel, run};
use super::{VulkanDevice, VulkanStorage};
use crate::{DType, Result};

fn fwht128_source() -> String {
    r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer Xb { float x[]; };
layout(set = 0, binding = 1) readonly buffer Sb { uint sign_bits[]; };
layout(set = 0, binding = 2) buffer Ob { float x_rot[]; };
layout(push_constant, std430) uniform PC {
    uint m;
    uint k;
    uint x_off;
} pc;
shared float s[128];
uint ld_sign_bit(uint g) {
    uint word = sign_bits[g >> 5u];
    return (word >> (g & 31u)) & 1u;
}
void main() {
    uint wg_id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint nblk_k = pc.k >> 7u;
    uint total_blk = pc.m * nblk_k;
    if (wg_id >= total_blk) { return; }
    uint row = wg_id / nblk_k;
    uint blk_idx = wg_id - row * nblk_k;
    uint blk_k = blk_idx * 128u;
    uint tid = gl_LocalInvocationID.x;
    uint row_base = pc.x_off + row * pc.k + blk_k;
    uint out_base = row * pc.k + blk_k;
    uint i0 = tid;
    uint i1 = tid + 64u;
    float v0 = x[row_base + i0];
    float v1 = x[row_base + i1];
    s[i0] = (ld_sign_bit(blk_k + i0) != 0u) ? -v0 : v0;
    s[i1] = (ld_sign_bit(blk_k + i1) != 0u) ? -v1 : v1;
    barrier();
    for (uint st = 0u; st < 6u; st++) {
        uint h = 1u << st;
        uint pair = tid & (h - 1u);
        uint grp = tid >> st;
        uint p0 = grp * (2u * h) + pair;
        uint p1 = p0 + h;
        float a = s[p0];
        float b = s[p1];
        barrier();
        s[p0] = a + b;
        s[p1] = a - b;
        barrier();
    }
    float inv = 0.08838834764831845;
    float a = s[tid];
    float b = s[tid + 64u];
    x_rot[out_base + tid] = (a + b) * inv;
    x_rot[out_base + tid + 64u] = (a - b) * inv;
}
"#
    .to_string()
}

fn matmul_source() -> String {
    r#"#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer Xb { float x_rot[]; };
layout(set = 0, binding = 1) readonly buffer Bb { uint blocks[]; };
layout(set = 0, binding = 2) buffer Yb { float y[]; };
layout(push_constant, std430) uniform PC {
    uint m;
    uint n;
    uint k;
} pc;
uint ld_byte(uint byte_off) {
    return (blocks[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu;
}
float apply_code(uint c, float v) {
    if (c == 1u) { return v; }
    if (c == 2u) { return -v; }
    return 0.0;
}
shared float red[64];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg_id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint wg_stride = gl_NumWorkGroups.x * gl_NumWorkGroups.y;
    uint nb = pc.k >> 7u;
    uint row_bytes = nb * 34u;
    uint total = pc.m * pc.n;
    for (uint task = wg_id; task < total; task += wg_stride) {
        uint r = task / pc.n;
        uint col = task - r * pc.n;
        uint wbase = col * row_bytes;
        uint xbase = r * pc.k;
        float acc = 0.0;
        for (uint bi = 0u; bi < nb; bi++) {
            uint boff = wbase + bi * 34u;
            uint d_bits = ld_byte(boff) | (ld_byte(boff + 1u) << 8u);
            float d = unpackHalf2x16(d_bits).x;
            uint qoff = boff + 2u;
            uint xoff = xbase + bi * 128u;
            float sum = 0.0;
            // 64 threads handle 2 weights (64/2=32 bytes? Actually handle bi*128 + tid and +64).
            uint elem0 = tid;
            uint b0 = ld_byte(qoff + (elem0 >> 2u));
            uint c0 = (b0 >> ((elem0 & 3u) * 2u)) & 3u;
            sum += apply_code(c0, x_rot[xoff + elem0]);
            uint elem1 = tid + 64u;
            uint b1 = ld_byte(qoff + (elem1 >> 2u));
            uint c1 = (b1 >> ((elem1 & 3u) * 2u)) & 3u;
            sum += apply_code(c1, x_rot[xoff + elem1]);
            acc = fma(d, sum, acc);
        }
        red[tid] = acc;
        barrier();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (tid < s) { red[tid] += red[tid + s]; }
            barrier();
        }
        if (tid == 0u) {
            y[r * pc.n + col] = red[0];
        }
        barrier();
    }
}
"#
    .to_string()
}

/// Applies signed Block-128 Hadamard transform `H(s ⊙ x)` on Vulkan (`x` `[M, K]`, F32).
pub(crate) fn fwht128_signed_f32(
    dev: &VulkanDevice,
    x: &VulkanStorage,
    x_off: usize,
    sign: &VulkanStorage,
    m: usize,
    k: usize,
) -> Result<VulkanStorage> {
    let out = dev.alloc_buffer(m * k, DType::F32)?;
    if m == 0 || k == 0 {
        return Ok(out);
    }
    let kern = kernel(dev, "vk_bonsai_fwht128_f32", 3, 12, fwht128_source)?;
    let mut push = Vec::with_capacity(12);
    push.extend_from_slice(&(m as u32).to_le_bytes());
    push.extend_from_slice(&(k as u32).to_le_bytes());
    push.extend_from_slice(&(x_off as u32).to_le_bytes());
    let groups = grid_2d(dev, m * (k / 128));
    run(dev, &kern, &[x, sign, &out], &push, groups)?;
    Ok(out)
}

/// Computes `y[M, N] = x_rot[M, K] · dequant(blocks)^T` for `Q2_0_G128` on Vulkan.
pub(crate) fn q2_0_g128_matmul_f32(
    dev: &VulkanDevice,
    x_rot: &VulkanStorage,
    blocks: &VulkanStorage,
    m: usize,
    n: usize,
    k: usize,
) -> Result<VulkanStorage> {
    let out = dev.alloc_buffer(m * n, DType::F32)?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(out);
    }
    let kern = kernel(dev, "vk_bonsai_q2_matmul_f32", 3, 12, matmul_source)?;
    let mut push = Vec::with_capacity(12);
    push.extend_from_slice(&(m as u32).to_le_bytes());
    push.extend_from_slice(&(n as u32).to_le_bytes());
    push.extend_from_slice(&(k as u32).to_le_bytes());
    let groups = grid_2d(dev, m * n);
    run(dev, &kern, &[x_rot, blocks, &out], &push, groups)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        use naga::front::glsl::{Frontend, Options};
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = Frontend::default()
            .parse(&Options::from(naga::ShaderStage::Compute), src)
            .unwrap_or_else(|e| panic!("bonsai glsl parse failed: {e:?}\n{src}"));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("bonsai glsl validation failed: {e:?}"));
    }

    #[test]
    fn bonsai_shaders_validate() {
        validate(&fwht128_source());
        validate(&matmul_source());
    }
}
