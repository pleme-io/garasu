use std::process::ExitCode;

const USAGE: &str = "usage: garasu-scene [--addr HOST:PORT]

Serves garasu-scene/1 over TCP and shows each scene in a GPU window:
a client uploads meshes, a look and a camera, polls the window's input
events and asks for picks and captures.
--addr  the listen address (default: $GARASU_SCENE_ADDR, else 127.0.0.1:7417)
";

fn main() -> ExitCode {
    let mut addr = garasu::scene::addr();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--addr" => match args.next() {
                Some(a) => addr = a,
                None => {
                    eprintln!("garasu-scene: --addr takes HOST:PORT\n{USAGE}");
                    return ExitCode::FAILURE;
                }
            },
            "--help" | "-h" => {
                print!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("garasu-scene: unknown argument {other}\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
    }
    match garasu::scene::window::run(&addr) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("garasu-scene: {e}");
            ExitCode::FAILURE
        }
    }
}
