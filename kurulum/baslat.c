/* MocapStudio.exe: starts the bundled Python without a console window. Arguments (dropped files) are passed on. */
#include <windows.h>
#include <wchar.h>
int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, LPWSTR args, int show) {
    static wchar_t dir[4096], cmd[32000]; DWORD n = GetModuleFileNameW(NULL, dir, 4000); STARTUPINFOW si = {sizeof si}; PROCESS_INFORMATION pi;
    while (n && dir[n - 1] != L'\\') n--;
    dir[n ? n - 1 : 0] = 0;
    SetEnvironmentVariableW(L"PYTHONPATH", dir); SetEnvironmentVariableW(L"PYTHONHOME", NULL); SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1"); SetEnvironmentVariableW(L"PYTHONDONTWRITEBYTECODE", L"1"); SetEnvironmentVariableW(L"QT_PLUGIN_PATH", NULL);
    _snwprintf(cmd, 31999, L"\"%ls\\python\\pythonw.exe\" -X utf8 -m mocapstudio %ls", dir, args);
    if (!CreateProcessW(NULL, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) { MessageBoxW(NULL, L"Program dosyalar\u0131 eksik. L\u00fctfen MocapStudio'yu yeniden kurun.", L"MocapStudio", MB_ICONERROR); return 1; }
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); return 0;
}
