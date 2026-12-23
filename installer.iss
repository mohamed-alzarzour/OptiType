; ==============================================================================
; OptiType v8.0 — Modern Dark-Branded Windows Installer (Inno Setup 6.6+)
; ==============================================================================
; Streamlined 2-click installation matching OptiType's Obsidian / Electric Blue
; / Bio-Green brand aesthetic:
;   Welcome ("Type with your eyes.") -> Install Folder + Shortcut -> Installing -> Launch
; ==============================================================================

[Setup]
AppId={{8E9B7D4A-4C3F-4B21-9A6E-0F717A9E8000}
AppName=OptiType
AppVersion=8.0.0
AppVerName=OptiType v8.0
AppPublisher=Mohamed Alzarzour
AppPublisherURL=https://moha5o.me
AppSupportURL=https://optitype.moha5o.me
AppUpdatesURL=https://github.com/mohamed-alzarzour/OptiType/releases
AppCopyright=Copyright (c) 2026 Mohamed Alzarzour
DefaultDirName={autopf}\OptiType
DefaultGroupName=OptiType
OutputDir=Output
OutputBaseFilename=OptiType_Setup_8.0.0
Compression=lzma2/max
SolidCompression=yes
SetupIconFile=assets\logo.ico
UninstallDisplayIcon={app}\OptiType.exe
UninstallDisplayName=OptiType
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

; Streamlined modern flow (removes old Next -> Next -> Next filler screens)
DisableWelcomePage=no
DisableProgramGroupPage=yes
DisableReadyPage=yes

; Custom Obsidian / Electric-Blue / Bio-Green visual branding
#if VER >= 0x06070000
WizardStyle=modern dark polar includetitlebar hidebevels
#elif VER >= 0x06060000
WizardStyle=modern dark polar includetitlebar
#else
WizardStyle=modern
#endif
WizardSizePercent=125,115
WizardResizable=no
WizardImageFile=assets\installer\wizard_sidebar.bmp
WizardSmallImageFile=assets\installer\wizard_header.bmp
WizardImageStretch=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupWindowTitle=OptiType Setup
WelcomeLabel1=Type with your eyes.
WelcomeLabel2=OptiType transforms any standard webcam into a hands-free spatial gaze keyboard and translucent desktop overlay — 100%% offline and free to use.%n%n• 6-zone spatial gaze keyboard & desktop overlay%n• Offline English & Turkish word prediction%n• Blink-tolerant dwell & 5 adaptive ML classifiers%n%nFree for personal & accessibility use. All Rights Reserved.
WizardSelectDir=Choose Install Folder
SelectDirDesc=Pick where OptiType should be installed on your PC.
SelectDirLabel3=OptiType will be installed into the folder below.
WizardInstalling=Installing OptiType
InstallingLabel=Setting up the gaze engine, ML models, and desktop overlay...
FinishedHeadingLabel=OptiType is ready.
FinishedLabelNoIcons=OptiType v8.0 has been installed on your computer. Click Finish to launch hands-free eye typing.
FinishedLabel=OptiType v8.0 has been installed on your computer. Launch it now to start hands-free eye typing.
UninstallAppTitle=Uninstall OptiType
UninstallAppFullTitle=Uninstall OptiType v8.0
ConfirmUninstall=Are you sure you want to remove OptiType from your computer?
UninstallStatusLabel=Removing OptiType files and shortcuts...
UninstalledAll=OptiType has been cleanly removed from your computer.

[Files]
Source: "assets\installer\wizard_accent.bmp"; Flags: dontcopy
Source: "dist\OptiType\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "assets\logo.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\OptiType\OptiType"; Filename: "{app}\OptiType.exe"; IconFilename: "{app}\logo.ico"
Name: "{autoprograms}\OptiType\Uninstall OptiType"; Filename: "{uninstallexe}"
Name: "{autodesktop}\OptiType"; Filename: "{app}\OptiType.exe"; IconFilename: "{app}\logo.ico"; Check: ShouldCreateDesktopIcon

[Run]
Filename: "{app}\OptiType.exe"; Description: "Launch OptiType now"; Flags: nowait postinstall skipifsilent

[Code]
var
  DesktopCheck: TNewCheckBox;
  TopAccentBar: TBitmapImage;
  UninstAccentBar: TBitmapImage;

#if VER < 0x06060000
function DwmSetWindowAttribute(hwnd: HWND; dwAttribute: DWORD; var pvAttribute: Integer; cbAttribute: DWORD): Longint;
  external 'DwmSetWindowAttribute@dwmapi.dll stdcall delayload';
#endif

function ShouldCreateDesktopIcon: Boolean;
begin
  Result := (DesktopCheck <> nil) and DesktopCheck.Checked;
end;

procedure InitializeWizard;
#if VER < 0x06060000
var
  DarkMode: Integer;
#endif
begin
  // Crisp modern Windows typography
  WizardForm.Font.Name := 'Segoe UI';
  WizardForm.WelcomeLabel1.Font.Name := 'Segoe UI';
  WizardForm.WelcomeLabel1.Font.Size := 18;
  WizardForm.WelcomeLabel1.Font.Style := [fsBold];
  WizardForm.WelcomeLabel2.Font.Size := 10;

  WizardForm.FinishedHeadingLabel.Font.Name := 'Segoe UI';
  WizardForm.FinishedHeadingLabel.Font.Size := 18;
  WizardForm.FinishedHeadingLabel.Font.Style := [fsBold];
  WizardForm.FinishedHeadingLabel.Font.Color := $006ECF41; // Bio-Green (#41cf6e in BGR)

  WizardForm.PageNameLabel.Font.Size := 12;
  WizardForm.PageNameLabel.Font.Style := [fsBold];

  // Top luminous cyan -> bio-green hairline across the entire installer window
  ExtractTemporaryFile('wizard_accent.bmp');
  TopAccentBar := TBitmapImage.Create(WizardForm);
  TopAccentBar.Parent := WizardForm;
  TopAccentBar.Left := 0;
  TopAccentBar.Top := 0;
  TopAccentBar.Width := WizardForm.ClientWidth;
  TopAccentBar.Height := ScaleY(3);
  TopAccentBar.Stretch := True;
  TopAccentBar.Bitmap.LoadFromFile(ExpandConstant('{tmp}\wizard_accent.bmp'));
  TopAccentBar.BringToFront;

  // Merge Desktop Shortcut toggle right onto the Install Folder page (removes extra Tasks page)
  DesktopCheck := TNewCheckBox.Create(WizardForm);
  DesktopCheck.Parent := WizardForm.SelectDirPage;
  DesktopCheck.Caption := 'Create a Desktop shortcut for OptiType';
  DesktopCheck.Left := WizardForm.DirEdit.Left;
  DesktopCheck.Top := WizardForm.DirEdit.Top + WizardForm.DirEdit.Height + ScaleY(20);
  DesktopCheck.Width := WizardForm.SelectDirPage.Width - DesktopCheck.Left - ScaleX(16);
  DesktopCheck.Height := ScaleY(22);
  DesktopCheck.Checked := True;
  DesktopCheck.Font.Size := 10;

#if VER < 0x06060000
  // Fallback dark obsidian palette for older Inno Setup 6.0 - 6.5 compilers
  try
    DarkMode := 1;
    DwmSetWindowAttribute(WizardForm.Handle, 20, DarkMode, SizeOf(DarkMode));
  except
  end;

  WizardForm.Color := $00120A07;                // #070a12
  WizardForm.WelcomePage.Color := $00120A07;
  WizardForm.InnerPage.Color := $00120A07;
  WizardForm.FinishedPage.Color := $00120A07;
  WizardForm.MainPanel.Color := $001A0E0A;      // #0a0e1a
  WizardForm.Bevel.Visible := False;
  WizardForm.Bevel1.Visible := False;

  WizardForm.Font.Color := $00FFF2EE;           // #eef2ff
  WizardForm.WelcomeLabel1.Font.Color := $00FFF2EE;
  WizardForm.WelcomeLabel2.Font.Color := $00C4A69A; // #9aa6c4
  WizardForm.PageNameLabel.Font.Color := $00FFF2EE;
  WizardForm.PageDescriptionLabel.Font.Color := $00C4A69A;
  WizardForm.SelectDirLabel.Font.Color := $00FFF2EE;
  WizardForm.SelectDirBrowseLabel.Font.Color := $00C4A69A;
  WizardForm.DiskSpaceLabel.Font.Color := $00C4A69A;
  WizardForm.DirEdit.Color := $0022130E;        // #0e1322
  WizardForm.DirEdit.Font.Color := $00FFF2EE;
  WizardForm.StatusLabel.Font.Color := $00F8A018; // Electric Blue (#18a0f8)
  WizardForm.FilenameLabel.Font.Color := $00C4A69A;
  WizardForm.FinishedLabel.Font.Color := $00C4A69A;
  WizardForm.RunList.Color := $00120A07;
  WizardForm.RunList.Font.Color := $00FFF2EE;
  DesktopCheck.Font.Color := $00FFF2EE;
#endif
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpWelcome then
    WizardForm.NextButton.Caption := 'Get Started  ->'
  else if CurPageID = wpSelectDir then
    WizardForm.NextButton.Caption := 'Install OptiType'
  else if CurPageID = wpFinished then
    WizardForm.NextButton.Caption := 'Finish';
end;

procedure InitializeUninstallProgressForm;
var
  AccentPath: String;
#if VER < 0x06060000
  DarkMode: Integer;
#endif
begin
  if UninstallSilent then
    Exit;

  // Match OptiType Setup typography
  UninstallProgressForm.Font.Name := 'Segoe UI';
  UninstallProgressForm.PageNameLabel.Font.Name := 'Segoe UI';
  UninstallProgressForm.PageNameLabel.Font.Size := 12;
  UninstallProgressForm.PageNameLabel.Font.Style := [fsBold];

  // Match the 3px luminous cyan -> bio-green top accent hairline
  AccentPath := ExpandConstant('{app}\_internal\assets\installer\wizard_accent.bmp');
  if not FileExists(AccentPath) then
    AccentPath := ExpandConstant('{app}\assets\installer\wizard_accent.bmp');

  if FileExists(AccentPath) then
  begin
    UninstAccentBar := TBitmapImage.Create(UninstallProgressForm);
    UninstAccentBar.Parent := UninstallProgressForm;
    UninstAccentBar.Left := 0;
    UninstAccentBar.Top := 0;
    UninstAccentBar.Width := UninstallProgressForm.ClientWidth;
    UninstAccentBar.Height := ScaleY(3);
    UninstAccentBar.Stretch := True;
    UninstAccentBar.Bitmap.LoadFromFile(AccentPath);
    UninstAccentBar.BringToFront;
  end;

#if VER < 0x06060000
  // Fallback dark obsidian palette for older Inno Setup 6.0 - 6.5 compilers
  try
    DarkMode := 1;
    DwmSetWindowAttribute(UninstallProgressForm.Handle, 20, DarkMode, SizeOf(DarkMode));
  except
  end;

  UninstallProgressForm.Color := $00120A07;
  UninstallProgressForm.InnerPage.Color := $00120A07;
  UninstallProgressForm.MainPanel.Color := $001A0E0A;
  UninstallProgressForm.Bevel.Visible := False;
  UninstallProgressForm.Bevel1.Visible := False;

  UninstallProgressForm.Font.Color := $00FFF2EE;
  UninstallProgressForm.PageNameLabel.Font.Color := $00FFF2EE;
  UninstallProgressForm.PageDescriptionLabel.Font.Color := $00C4A69A;
  UninstallProgressForm.StatusLabel.Font.Color := $00F8A018;
#endif
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataDir: String;
begin
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
  begin
    UserDataDir := ExpandConstant('{userappdata}\OptiType');
    if DirExists(UserDataDir) then
    begin
      if MsgBox(
        'Do you also want to delete your saved OptiType settings, calibration sessions, and personalized ML models?' + #13#10 + #13#10 + UserDataDir,
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON2
      ) = IDYES then
      begin
        DelTree(UserDataDir, True, True, True);
      end;
    end;
  end;
end;
