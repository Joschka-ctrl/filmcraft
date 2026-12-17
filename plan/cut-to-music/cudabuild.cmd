@echo off
call "D:\dev\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set RUSTUP_HOME=D:\dev\rustup
set CARGO_HOME=D:\dev\cargo
set CUDA_PATH=D:\dev\cuda
set CUDA_COMPUTE_CAP=61
set PATH=D:\dev\cargo\bin;D:\dev\cuda\bin;%PATH%
cd /d D:\Users\peete\AppData\Local\Programs\artCraftVideo\filmcraft
%*

