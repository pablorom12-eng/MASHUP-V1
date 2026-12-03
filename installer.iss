[Setup]
AppName=Mashup Studio
AppVersion=1.0
DefaultDirName={autopf}\Mashup Studio
DefaultGroupName=Mashup Studio
OutputBaseFilename=MashupStudio-Setup
OutputDir=installer
Compression=lzma2/fast
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
[Files]
Source: "dist\MashupStudio\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\Mashup Studio"; Filename: "{app}\MashupStudio.exe"
Name: "{autodesktop}\Mashup Studio"; Filename: "{app}\MashupStudio.exe"
[Run]
Filename: "{app}\MashupStudio.exe"; Description: "Abrir Mashup Studio"; Flags: postinstall nowait skipifsilent
