{
  description = "Minimal devshell: uv manages its own Python interpreters and packages";

  inputs = {
    nixpkgs.url = "nixpkgs/nixos-26.05";
  };

  outputs =
    { self, nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };

      # Runtime libraries a uv-managed (portable, dynamically linked) CPython
      # build needs to find via NIX_LD/LD_LIBRARY_PATH on NixOS.
      libPath = pkgs.lib.makeLibraryPath [
        pkgs.stdenv.cc.cc.lib
        pkgs.zlib
        pkgs.openssl
        pkgs.libffi
        pkgs.sqlite
        pkgs.ncurses
        pkgs.readline
        pkgs.bzip2
        pkgs.xz
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ pkgs.uv ];

        env = {
          NIX_LD_LIBRARY_PATH = libPath;
          NIX_LD = pkgs.lib.fileContents "${pkgs.stdenv.cc}/nix-support/dynamic-linker";

          LD_LIBRARY_PATH = libPath;

          # No Python is provided by Nix; uv downloads and manages its own
          # interpreters under its default install dir (~/.local/share/uv/python).
          UV_PYTHON_PREFERENCE = "only-managed";
          UV_PYTHON_DOWNLOADS = "automatic";

          # Matches requires-python in macanudo/entrenamiento/pyproject.toml,
          # so the uv-managed interpreter stays compatible with the remote machine.
          UV_PYTHON = "3.13";
        };

        shellHook = ''
          echo "uv devshell ready."
        '';
      };
    };
}
