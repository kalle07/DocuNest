#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

#define AppName "DocuVela"
#define AppExeName "DocuVela.exe"

[Setup]
AppId={{76A14453-BAF7-4209-BB42-BD2EE5B378A4}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=DocuVela
DefaultDirName={autopf}\DocuVela
DefaultGroupName=DocuVela
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UninstallDisplayName=DocuVela
UninstallDisplayIcon={app}\{#AppExeName}
OutputDir=..\dist\installer
OutputBaseFilename=DocuVela-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\frontend\static\icons\docuvela.ico
WizardSmallImageFile=..\frontend\static\icons\docuvela-installer-55.bmp
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
CloseApplications=yes
CloseApplicationsFilter=DocuVela.exe
RestartApplications=no
SetupLogging=yes
UsePreviousAppDir=no

[Messages]
WizardPreparing=Preparing DocuVela
WelcomeLabel1=Welcome to DocuVela
WelcomeLabel2=This wizard will guide you through installing DocuVela {#AppVersion}. Your models, documents, Knowledge libraries and chats remain in your Windows user profile.
PreparingDesc=Setup is preparing to install DocuVela on your computer.
WizardInstalling=Installing DocuVela
InstallingLabel=Please wait while Setup installs DocuVela on your computer.
FinishedHeadingLabel=DocuVela installation is complete
FinishedLabel=Setup has finished installing DocuVela. You can launch it using the installed shortcuts.
FinishedLabelNoIcons=Setup has finished installing DocuVela on your computer.

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[InstallDelete]
; PyInstaller's onedir runtime is self-contained in _internal. Remove the old
; runtime on upgrade so DLLs/modules removed in newer releases do not linger.
; No executable-adjacent or former-product model folders are searched by the application.
Type: filesandordirs; Name: "{app}\_internal"

; User data is intentionally not created by Setup. In an all-users install,
; {localappdata} belongs to the account running the elevated installer. run.py
; creates the folders at first launch under each Windows user's own profile.
[Files]
Source: "..\dist\DocuVela\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\DocuVela"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\DocuVela"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Launch DocuVela"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
var
  ShouldDeleteUserData: Boolean;

function HasCommandLineParameter(const Parameter: String): Boolean;
var
  Index: Integer;
begin
  Result := False;
  for Index := 1 to ParamCount do
  begin
    if CompareText(ParamStr(Index), Parameter) = 0 then
    begin
      Result := True;
      Exit;
    end;
  end;
end;

function InitializeUninstall(): Boolean;
var
  UserDataPath: String;
begin
  Result := True;
  UserDataPath := ExpandConstant('{localappdata}\DocuVela');
  ShouldDeleteUserData := HasCommandLineParameter('/DELETEUSERDATA');

  { Silent uninstall keeps user data unless deletion was explicitly requested. }
  if (not ShouldDeleteUserData) and
     (not HasCommandLineParameter('/SILENT')) and
     (not HasCommandLineParameter('/VERYSILENT')) and
     DirExists(UserDataPath) then
  begin
    ShouldDeleteUserData := MsgBox(
      'Keep your downloaded GGUF models, Knowledge libraries, imported files, chats, settings and logs?'
      + #13#10 + #13#10
      + 'Choose Yes to KEEP this data (recommended).'
      + #13#10
      + 'Choose No to permanently DELETE:'
      + #13#10 + UserDataPath,
      mbConfirmation, MB_YESNO or MB_DEFBUTTON1) = IDNO;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataPath: String;
begin
  if (CurUninstallStep = usPostUninstall) and ShouldDeleteUserData then
  begin
    UserDataPath := ExpandConstant('{localappdata}\DocuVela');
    if DirExists(UserDataPath) then
    begin
      if not DelTree(UserDataPath, True, True, True) then
      begin
        MsgBox(
          'DocuVela was uninstalled, but some user data could not be removed.'
          + #13#10 + 'You can remove this folder manually:'
          + #13#10 + UserDataPath,
          mbError, MB_OK);
      end;
    end;
  end;
end;
