{
  description = "Qwen4 benchmark and reporting environment for Jetson AGX Thor";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/b40629efe5d6ec48dd1efba650c797ddbd39ace0";
  outputs = { nixpkgs, ... }:
    let
      system = "aarch64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3.withPackages (p: [
        p.httpx p.tokenizers p.pytest p.pytest-cov p.matplotlib
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.docker-client pkgs.git ];
      };
    };
}
