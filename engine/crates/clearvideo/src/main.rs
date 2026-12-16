//! ClearVideo: replays recorded MJPEG through the enhancement pipeline (`offline`).

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use clearvideo::look::Look;
use clearvideo::offline;
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Run the enhancement chain (default true); `false` is the bypass.
    #[arg(long, global = true, value_name = "BOOL")]
    enhance: Option<bool>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Process an .mjpeg file (JPEG packets back to back) into raw rgb24 1920x1080 frames, with the per-frame
    /// scalars in <OUTPUT>.jsonl.
    Offline {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Apply the look in this look.toml (see the tray's tunables) to the whole take; the file must exist.
        /// Without it the default look applies: `offline` never reads the user's look.toml itself.
        #[arg(long, value_name = "FILE")]
        look: Option<PathBuf>,
        /// Debugging: also write the engine's person-segmentation inputs, the masks computed from them and the
        /// pre-chain outputs they came from into this directory (with a background mode in --look), to check them
        /// against cv2 and the fp32 Longpipe.
        #[arg(long, value_name = "DIR")]
        dump_seg: Option<PathBuf>,
        /// Debugging: sampled pre outputs and hand inputs for the parity driver.
        #[arg(long, value_name = "DIR")]
        dump_hands: Option<PathBuf>,
        /// With --dump-seg: only the first N frames (default: all).
        #[arg(long, value_name = "N", requires = "dump_seg")]
        dump_frames: Option<usize>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Offline { input, output, look, dump_seg, dump_frames, dump_hands } => {
            let look = match look {
                Some(path) => Look::read(&path)?.with_context(|| format!("--look {}: no such file", path.display()))?,
                None => Look::default(),
            };
            let dump = dump_seg.as_deref().map(|dir| (dir, dump_frames.unwrap_or(usize::MAX)));
            offline::offline(cli.enhance.unwrap_or(true), &look, &input, &output, dump, dump_hands.as_deref())
        }
    }
}
