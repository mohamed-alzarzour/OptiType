[Setup]
AppName=OptiType
AppVersion=7.0
AppPublisher=Mohamed Alzarzour
AppCopyright=Copyright (c) 2026 Mohamed Alzarzour
DefaultDirName={autopf}\OptiType
DefaultGroupName=OptiType
OutputDir=Output
OutputBaseFilename=OptiType_Setup
Compression=lzma
SolidCompression=yes
SetupIconFile=assets\logo.ico
UninstallDisplayIcon={app}\OptiType.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=LICENSE
WizardStyle=modern
WizardSizePercent=120

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop icon"; GroupDescription: "Additional icons:"; Flags: unchecked

[Files]
Source: "dist\OptiType\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "assets\logo.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\OptiType"; Filename: "{app}\OptiType.exe"; IconFilename: "{app}\logo.ico"
Name: "{group}\Uninstall OptiType"; Filename: "{uninstallexe}"
Name: "{commondesktop}\OptiType"; Filename: "{app}\OptiType.exe"; Tasks: desktopicon; IconFilename: "{app}\logo.ico"

[Run]
Filename: "{app}\OptiType.exe"; Description: "Launch OptiType"; Flags: nowait postinstall skipifsilent
