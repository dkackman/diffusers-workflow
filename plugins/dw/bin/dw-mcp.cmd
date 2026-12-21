@echo off
rem Starts the dw-mcp that `dw setup` installed (macOS, Linux: dw-mcp beside this file).
rem %USERPROFILE%, not HOME: Windows does not set HOME.
"%USERPROFILE%\.local\share\diffusers-workflow\bin\dw-mcp.exe" %*
