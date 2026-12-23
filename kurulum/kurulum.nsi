Unicode true
!include "MUI2.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"
Name "MocapStudio"
OutFile "${CIKTI}"
InstallDir "$LOCALAPPDATA\Programs\MocapStudio"
InstallDirRegKey HKCU "Software\MocapStudio" "Klasor"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64
BrandingText "MocapStudio ${SURUM}"
!define MUI_ICON "simge.ico"
!define MUI_UNICON "simge.ico"
!define MUI_WELCOMEPAGE_TEXT "Videodan gövde, parmak, yüz ve göz hareketi yakalayan program bilgisayarınıza kurulacak.$\r$\n$\r$\nYönetici izni gerekmez. İlk yakalamada yapay zekâ modelleri (yaklaşık 2,2 GB) bir kez indirilir; sonrasında internet gerekmez ve videolarınız bilgisayarınızdan çıkmaz."
!define MUI_FINISHPAGE_RUN "$INSTDIR\MocapStudio.exe"
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\KILAVUZ.html"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Kullanım kılavuzunu aç"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "LISANS.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Turkish"
VIProductVersion "${SURUM}.0"
VIAddVersionKey /LANG=1055 "ProductName" "MocapStudio"
VIAddVersionKey /LANG=1055 "FileDescription" "MocapStudio Kurulumu"
VIAddVersionKey /LANG=1055 "FileVersion" "${SURUM}"
VIAddVersionKey /LANG=1055 "LegalCopyright" "MocapStudio"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "MocapStudio 64 bit Windows 10 (1903) veya üzerini gerektirir." /SD IDOK
    Abort
  ${EndIf}
FunctionEnd

; never installs into a folder that holds somebody else's files
Function OwnFolder
  ${IfNot} ${FileExists} "$INSTDIR\MocapStudio.exe"
    ${DirState} "$INSTDIR" $0
    ${If} $0 == 1
      StrCpy $INSTDIR "$INSTDIR\MocapStudio"
      ${IfNot} ${FileExists} "$INSTDIR\MocapStudio.exe"
        ${DirState} "$INSTDIR" $0
        ${If} $0 == 1
          MessageBox MB_ICONSTOP "Seçilen klasör boş değil: $INSTDIR$\r$\nLütfen boş bir klasör seçin." /SD IDOK
          Abort
        ${EndIf}
      ${EndIf}
    ${EndIf}
  ${EndIf}
FunctionEnd

; a running program keeps its files locked: replacing half of them would break it, and unsaved measurements would be lost
Function WaitClosed
  StrCpy $1 0
  IfFileExists "$INSTDIR\python\pythonw.exe" 0 tamam
  SetFileAttributes "$INSTDIR\python\pythonw.exe" NORMAL        ; a read-only file must not look like a running program
  yine:
  ClearErrors
  FileOpen $0 "$INSTDIR\python\pythonw.exe" a
  IfErrors dolu
  FileClose $0
  Goto tamam
  dolu:
  ${If} ${Silent}
    IntOp $1 $1 + 1
    ${If} $1 > 120
      Abort
    ${EndIf}
    Sleep 1000
    Goto yine
  ${EndIf}
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "MocapStudio şu anda açık.$\r$\n$\r$\nÖnce programda Dosya › Projeyi kaydet ile çalışmanızı kaydedin, programı kapatın, sonra Yeniden Dene düğmesine basın." IDRETRY yine
  Abort
  tamam:
  ClearErrors
FunctionEnd

Section "Program"
  Call OwnFolder
  Call WaitClosed
  SetOutPath "$INSTDIR"
  ; an older version of this program is replaced completely, models live elsewhere
  ${If} ${FileExists} "$INSTDIR\MocapStudio.exe"
    RMDir /r "$INSTDIR\python"
    RMDir /r "$INSTDIR\mocapstudio"
    RMDir /r "$INSTDIR\guncelleme"
  ${EndIf}
  File /r "${KAYNAK}/*.*"
  WriteUninstaller "$INSTDIR\Kaldir.exe"
  CreateShortCut "$SMPROGRAMS\MocapStudio.lnk" "$INSTDIR\MocapStudio.exe"
  CreateShortCut "$DESKTOP\MocapStudio.lnk" "$INSTDIR\MocapStudio.exe"
  WriteRegStr HKCU "Software\MocapStudio" "Klasor" "$INSTDIR"
  WriteRegStr HKCU "Software\Classes\.mocapstudio" "" "MocapStudio.Proje"
  WriteRegStr HKCU "Software\Classes\MocapStudio.Proje" "" "MocapStudio projesi"
  WriteRegStr HKCU "Software\Classes\MocapStudio.Proje\DefaultIcon" "" "$INSTDIR\MocapStudio.exe,0"
  WriteRegStr HKCU "Software\Classes\MocapStudio.Proje\shell\open\command" "" '"$INSTDIR\MocapStudio.exe" "%1"'
  !define U "Software\Microsoft\Windows\CurrentVersion\Uninstall\MocapStudio"
  WriteRegStr HKCU "${U}" "DisplayName" "MocapStudio"
  WriteRegStr HKCU "${U}" "DisplayVersion" "${SURUM}"
  WriteRegStr HKCU "${U}" "DisplayIcon" "$INSTDIR\MocapStudio.exe"
  WriteRegStr HKCU "${U}" "UninstallString" '"$INSTDIR\Kaldir.exe"'
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${U}" "EstimatedSize" "$0"
  ; started by the program itself for an update: open it again
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/YENIDEN" $1
  ${IfNot} ${Errors}
    Exec '"$INSTDIR\MocapStudio.exe"'
  ${EndIf}
SectionEnd

Section "Uninstall"
  ; only what was installed is removed; projects and exports are never stored here
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\mocapstudio"
  RMDir /r "$INSTDIR\guncelleme"
  RMDir /r "$INSTDIR\eklentiler"
  RMDir /r "$INSTDIR\LISANSLAR"
  Delete "$INSTDIR\MocapStudio.exe"
  Delete "$INSTDIR\yakala.cmd"
  Delete "$INSTDIR\KILAVUZ.html"
  Delete "$INSTDIR\Kaldir.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\MocapStudio.lnk"
  Delete "$DESKTOP\MocapStudio.lnk"
  DeleteRegKey HKCU "Software\Classes\.mocapstudio"
  DeleteRegKey HKCU "Software\Classes\MocapStudio.Proje"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MocapStudio"
  DeleteRegKey HKCU "Software\MocapStudio"
  IfFileExists "$LOCALAPPDATA\MocapStudio\modeller\*.*" 0 son
  MessageBox MB_YESNO "İndirilen yapay zekâ modelleri de (2,2 GB) silinsin mi?" /SD IDNO IDNO son
  RMDir /r "$LOCALAPPDATA\MocapStudio\modeller"
  son:
  RMDir /r "$LOCALAPPDATA\MocapStudio\ara"
  RMDir "$LOCALAPPDATA\MocapStudio"
SectionEnd
