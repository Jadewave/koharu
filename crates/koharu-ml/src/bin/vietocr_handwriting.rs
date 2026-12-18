use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use koharu_ml::vietocr_handwriting::VietOcrHandwriting;

#[derive(Debug, Parser)]
#[command(about = "Read Vietnamese handwriting from a text-block crop with VietOCR")]
struct Cli {
    #[arg(short, long, value_name = "FILE")]
    input: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();
    let image = image::open(cli.input)?;

    // ONNX Runtime needs no process-wide initialization, so `koharu_ml::init` is not called.
    let model = VietOcrHandwriting::load(koharu_ml::Device::cpu()).await?;
    println!("{}", model.inference(&image)?);
    Ok(())
}
