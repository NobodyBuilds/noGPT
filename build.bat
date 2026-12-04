@echo off
setlocal EnableExtensions

for %%I in ("%~dp0.") do set "ROOT=%%~fI"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "BUILD_TMP=%ROOT%\build\tmp"
if not exist "%BUILD_TMP%" mkdir "%BUILD_TMP%"
set "TEMP=%BUILD_TMP%"
set "TMP=%BUILD_TMP%"
if not exist "%VCVARS%" (
    echo Visual Studio 2022 x64 build tools were not found.
    exit /b 1
)
call "%VCVARS%"
if errorlevel 1 exit /b 1

call "%ROOT%\noMlp\compile\compile.bat"
if errorlevel 1 exit /b 1

pushd "%ROOT%"
nvcc -std=c++17 -O3 -rdc=true -Xcompiler "/O2 /std:c++17 /MD" -I"%ROOT%" -I"%ROOT%\noMlp\include" main.cpp tokenizer.cpp transformer.cpp flash_attention.cu noMlp\lib\noMlp.lib -o noGPT.exe
set "BUILD_RESULT=%ERRORLEVEL%"
popd
if not "%BUILD_RESULT%"=="0" (
    echo noGPT build failed.
    exit /b %BUILD_RESULT%
)
echo Built "%ROOT%\noGPT.exe"
exit /b 0
