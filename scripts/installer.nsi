Unicode true
!ifndef CPU_PAYLOAD
!error "Build through scripts/build_package.ps1 to stage the CPU payload."
!endif
!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "Sections.nsh"
Name "Renigma Workbench"
OutFile "..\dist\RenigmaWorkbench-0.1.0-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\RenigmaWorkbench"
InstallDirRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID zlib
!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
Section "Workbench"
    SectionIn RO
    RMDir /r "$INSTDIR\_internal\native\cuda"
    SetOutPath "$INSTDIR"
    File /r "${CPU_PAYLOAD}\*"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    CreateDirectory "$SMPROGRAMS\Renigma Workbench"
    CreateShortcut "$SMPROGRAMS\Renigma Workbench\Renigma Workbench.lnk" "$INSTDIR\RenigmaWorkbench.exe"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench" "DisplayName" "Renigma Workbench"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench" "DisplayVersion" "0.1.0"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd
!if /FileExists "..\dist\RenigmaWorkbench\_internal\native\cuda\EULA.txt"
Section /o "NVIDIA GPU runtime" SEC_GPU
    SetOutPath "$INSTDIR\_internal\native\cuda"
    File /r "..\dist\RenigmaWorkbench\_internal\native\cuda\*"
SectionEnd
Function .onInit
    ${GetParameters} $R0
    ${GetOptions} $R0 "/GPU=" $R1
    StrCmp $R1 "1" 0 +2
        SectionSetFlags ${SEC_GPU} ${SF_SELECTED}
FunctionEnd
!endif
Section "Uninstall"
    Delete "$SMPROGRAMS\Renigma Workbench\Renigma Workbench.lnk"
    RMDir "$SMPROGRAMS\Renigma Workbench"
    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench"
    RMDir /r "$INSTDIR\_internal"
    Delete "$INSTDIR\RenigmaWorkbench.exe"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
SectionEnd
