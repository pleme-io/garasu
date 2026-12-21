{
  description = "Garasu (硝子) — GPU rendering engine: wgpu pipeline, text rendering, shader system, and winit integration";

  # substrate.rust.library dispatches over Cargo.gen.lock (the slim gen delta,
  # reconstructed to the full BuildSpec in pure Nix) — no crate2nix, no Cargo.nix.
  inputs.substrate.url = "github:pleme-io/substrate";

  outputs = { substrate, ... }:
    let
      library = substrate.rust.library {
        src = ./.;
      };
      sky = import <nix/fetchurl.nix> {
        name = "kloofendal_48d_partly_cloudy_puresky_1k.hdr";
        url = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/kloofendal_48d_partly_cloudy_puresky_1k.hdr";
        sha256 = "166p08m471168xp14slqascm06afnjlja89cnr9w78xqjx4wi57x";
      };
      testEnv = {
        RUST_TEST_NOCAPTURE = "1";
        GARASU_SKY_HDR = "${sky}";
      };
    in
    library // {
      checks = builtins.mapAttrs
        (_: checks: checks // {
          rust-test-garasu = checks.rust-test-garasu.overrideAttrs (_: testEnv);
        })
        library.checks;
    };
}
