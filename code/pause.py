# pause/resume one of my own runs: python pause.py suspend|resume PID
import ctypes,sys,subprocess
a,p=sys.argv[1],int(sys.argv[2]); c=subprocess.run(['powershell.exe','-NoProfile','-Command',f'(Get-CimInstance Win32_Process -Filter "ProcessId={p}").CommandLine'],capture_output=True,text=True).stdout
assert 'p_run.py' in c,'not my run'
k=ctypes.WinDLL('kernel32',use_last_error=True); k.OpenProcess.restype=ctypes.c_void_p; h=k.OpenProcess(0x0800,False,p); assert h
n=ctypes.WinDLL('ntdll'); f=n.NtSuspendProcess if a=='suspend' else n.NtResumeProcess; f.argtypes=[ctypes.c_void_p]; print(a,p,'status',f(h))
