//! Kernel timing: fresh zeroed output vs a reused one. `cargo run --release --example pad_bench`
use beaver_native::kernels::{pad_and_stack_into, VarParams};
use beaver_native::zeroed_f32;
use std::time::Instant;

fn main() {
    let threads: usize = std::env::var("T")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let (n, nv, len) = (10240usize, 17usize, 128usize);
    let mut seed = 1u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut offsets = vec![0i64];
    for _ in 0..n {
        offsets.push(offsets.last().unwrap() + 10 + (rnd() % 70) as i64);
    }
    let total = *offsets.last().unwrap() as usize;
    let data: Vec<Vec<f32>> = (0..nv)
        .map(|_| (0..total).map(|_| (rnd() % 1000) as f32 / 100.0).collect())
        .collect();
    let contents: Vec<&[f32]> = data.iter().map(|v| v.as_slice()).collect();
    let p = VarParams {
        center: 0.1,
        scale: 2.0,
        lo: -5.0,
        hi: 5.0,
        do_center: true,
        pad_value: 0.0,
        keep_inf: true,
    };
    let params = vec![p; nv];
    let reps = 20;
    let t = Instant::now();
    for _ in 0..reps {
        let mut out = zeroed_f32(n * nv * len).unwrap();
        pool.install(|| {
            pad_and_stack_into(
                &mut out, &contents, &offsets, &params, len, false, None, true,
            )
        });
        std::hint::black_box(&out);
    }
    let fresh = t.elapsed().as_secs_f64() / reps as f64;
    let mut out = vec![0.0f32; n * nv * len];
    let t = Instant::now();
    for _ in 0..reps {
        pool.install(|| {
            pad_and_stack_into(
                &mut out, &contents, &offsets, &params, len, false, None, true,
            )
        });
        std::hint::black_box(&out);
    }
    let reused = t.elapsed().as_secs_f64() / reps as f64;
    let t = Instant::now();
    for _ in 0..reps {
        let out = zeroed_f32(n * nv * len).unwrap();
        let mut s = 0.0f32;
        for i in (0..out.len()).step_by(1024) {
            s += out[i];
        }
        std::hint::black_box((&out, s));
    }
    let alloc = t.elapsed().as_secs_f64() / reps as f64;
    let t = Instant::now();
    for _ in 0..reps {
        let mut out = zeroed_f32(n * nv * len).unwrap();
        for i in (0..out.len()).step_by(1024) {
            out[i] = 1.0;
        }
        std::hint::black_box(&out);
    }
    let touch = t.elapsed().as_secs_f64() / reps as f64;
    println!("T={threads}: fresh {:.1} ms, reused {:.1} ms, calloc+read pages {:.1} ms, calloc+write pages {:.1} ms", fresh * 1e3, reused * 1e3, alloc * 1e3, touch * 1e3);
}
