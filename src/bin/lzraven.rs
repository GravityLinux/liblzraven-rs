// SPDX-License-Identifier: GPL-2.0-or-later
//! Command-line tool for inspecting and decompressing LZRAVEN streams and `pbzm` containers.

use std::env;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process;

use lzraven::{
    decode, decode_pbzm_chunk, decode_pbzm_chunk_prefix, decode_prefix, decode_with_limit,
    encode_pbzm_with_options, encode_with_options, inspect_stream, list_pbzm_chunks, BcjMode,
    EncodeOptions, PbzmReader, DEFAULT_PBZM_CHUNK_SIZE,
};

fn usage() -> ! {
    eprintln!(
        "Usage:
  lzraven encode      [-i FILE] [-o FILE] [--bcj auto|none|arm64|x86|both] [--phase 0..3] [--window N]
  lzraven decode      [-i FILE] [-o FILE] [--max-output N] [--prefix N]
  lzraven pbzm-encode [-i FILE] [-o FILE] [--chunk-size N] [--bcj auto|none|arm64|x86|both]
  lzraven pbzm-decode [-i FILE] [-o FILE]
  lzraven pbzm-chunk  [-i FILE] [-o FILE] [--expected N] [--prefix N]
  lzraven pbzm-list   [-i FILE]
  lzraven info        [-i FILE]"
    );
    process::exit(2);
}

fn read_input(path: Option<&str>) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    match path {
        Some(p) if p != "-" => {
            File::open(p)?.read_to_end(&mut buf)?;
        }
        _ => {
            io::stdin().read_to_end(&mut buf)?;
        }
    }
    Ok(buf)
}

fn write_output(path: Option<&str>, data: &[u8]) -> io::Result<()> {
    match path {
        Some(p) if p != "-" => {
            let mut f = BufWriter::new(File::create(p)?);
            f.write_all(data)?;
            f.flush()
        }
        _ => {
            let stdout = io::stdout();
            let mut lock = stdout.lock();
            lock.write_all(data)?;
            lock.flush()
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].as_str();
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut max_output: Option<usize> = None;
    let mut expected: Option<usize> = None;
    let mut prefix: Option<usize> = None;
    let mut bcj_arg: Option<String> = None;
    let mut phase: u8 = 0;
    let mut window: Option<usize> = None;
    let mut chunk_size: usize = DEFAULT_PBZM_CHUNK_SIZE;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                if i >= args.len() { usage(); }
                input = Some(args[i].clone());
            }
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() { usage(); }
                output = Some(args[i].clone());
            }
            "--max-output" => {
                i += 1;
                if i >= args.len() { usage(); }
                max_output = Some(args[i].parse().unwrap_or_else(|_| usage()));
            }
            "--expected" => {
                i += 1;
                if i >= args.len() { usage(); }
                expected = Some(args[i].parse().unwrap_or_else(|_| usage()));
            }
            "--prefix" => {
                i += 1;
                if i >= args.len() { usage(); }
                prefix = Some(args[i].parse().unwrap_or_else(|_| usage()));
            }
            "--bcj" => {
                i += 1;
                if i >= args.len() { usage(); }
                bcj_arg = Some(args[i].clone());
            }
            "--phase" => {
                i += 1;
                if i >= args.len() { usage(); }
                phase = args[i].parse().unwrap_or_else(|_| usage());
            }
            "--window" => {
                i += 1;
                if i >= args.len() { usage(); }
                window = Some(args[i].parse().unwrap_or_else(|_| usage()));
            }
            "--chunk-size" => {
                i += 1;
                if i >= args.len() { usage(); }
                chunk_size = args[i].parse().unwrap_or_else(|_| usage());
            }
            "-h" | "--help" => usage(),
            other if input.is_none() && !other.starts_with('-') => {
                input = Some(other.to_string());
            }
            _ => usage(),
        }
        i += 1;
    }

    let make_enc_opts = || {
        let bcj = match bcj_arg.as_deref() {
            None | Some("auto") => BcjMode::Auto,
            Some("none") => BcjMode::None,
            Some("arm64") => BcjMode::ForceArm64(phase & 3),
            Some("x86") => BcjMode::ForceX86,
            Some("both") => BcjMode::ForceBoth(phase & 3),
            _ => usage(),
        };
        let mut opts = EncodeOptions {
            bcj,
            ..EncodeOptions::default()
        };
        if let Some(w) = window {
            opts.window_size = w;
        }
        opts
    };

    let res: Result<(), Box<dyn std::error::Error>> = match cmd {
        "encode" => (|| {
            let data = read_input(input.as_deref())?;
            let out = encode_with_options(&data, make_enc_opts());
            write_output(output.as_deref(), &out)?;
            Ok(())
        })(),
        "pbzm-encode" => (|| {
            let data = read_input(input.as_deref())?;
            let out = encode_pbzm_with_options(&data, chunk_size, make_enc_opts());
            write_output(output.as_deref(), &out)?;
            Ok(())
        })(),
        "decode" => (|| {
            let data = read_input(input.as_deref())?;
            let out = if let Some(n) = prefix {
                decode_prefix(&data, n)?
            } else if let Some(lim) = max_output {
                decode_with_limit(&data, lim)?
            } else {
                decode(&data)?
            };
            write_output(output.as_deref(), &out)?;
            Ok(())
        })(),
        "pbzm-decode" => (|| {
            let reader_box: Box<dyn Read> = match input.as_deref() {
                Some(p) if p != "-" => Box::new(BufReader::new(File::open(p)?)),
                _ => Box::new(BufReader::new(io::stdin())),
            };
            let mut out_writer: Box<dyn Write> = match output.as_deref() {
                Some(p) if p != "-" => Box::new(BufWriter::new(File::create(p)?)),
                _ => Box::new(BufWriter::new(io::stdout())),
            };
            let mut pbzm = PbzmReader::new(reader_box)?;
            while let Some(chunk) = pbzm.next_chunk()? {
                out_writer.write_all(&chunk)?;
            }
            out_writer.flush()?;
            Ok(())
        })(),
        "pbzm-chunk" => (|| {
            let data = read_input(input.as_deref())?;
            let out = if let Some(n) = prefix {
                decode_pbzm_chunk_prefix(&data, n)?
            } else {
                decode_pbzm_chunk(&data, expected)?
            };
            write_output(output.as_deref(), &out)?;
            Ok(())
        })(),
        "pbzm-list" => (|| {
            let data = read_input(input.as_deref())?;
            let (hdr, chunks) = list_pbzm_chunks(&data)?;
            println!("pbzm chunk_size={} chunks={}", hdr.chunk_size, chunks.len());
            for c in chunks {
                println!(
                    "  chunk {:4}: offset={:10} unc={:10} comp={:10} codec={}",
                    c.index,
                    c.payload_offset,
                    c.uncompressed_size,
                    c.compressed_size,
                    if c.is_lzraven { "lzraven" } else { "raw" }
                );
            }
            Ok(())
        })(),
        "info" => (|| {
            let data = read_input(input.as_deref())?;
            let info = inspect_stream(&data)?;
            println!(
                "LZRAVEN magic=0x{:08x} dict_idx={} dict_size={} blocks={} consumed={}/{}",
                info.magic,
                info.dict_index,
                info.quantized_dict_size,
                info.blocks.len(),
                info.consumed_bytes,
                data.len()
            );
            for b in info.blocks {
                println!(
                    "  block {:4}: off={:8} psize={:7} flags=0x{:03x} (raw={} arm64={} phase={} x86={})",
                    b.index,
                    b.payload_offset,
                    b.payload_size,
                    b.flags,
                    b.is_raw(),
                    b.has_arm64_bcj(),
                    b.arm64_phase(),
                    b.has_x86_bcj()
                );
            }
            Ok(())
        })(),
        _ => usage(),
    };

    if let Err(e) = res {
        eprintln!("lzraven error: {e}");
        process::exit(1);
    }
}
