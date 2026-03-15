import os
import signal

def kill_api_server():
    killed = False
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            try:
                cmdline_path = f'/proc/{pid}/cmdline'
                if os.path.exists(cmdline_path):
                    with open(cmdline_path, 'rb') as f:
                        cmd = f.read().replace(b'\x00', b' ').decode(errors='ignore')
                        if 'api.py' in cmd and 'kill_server.py' not in cmd:
                            print(f'Found api.py running at PID {pid}')
                            os.kill(int(pid), signal.SIGKILL)
                            print(f'Killed PID {pid}')
                            killed = True
            except Exception as e:
                # Ignore permission errors or processes that terminate while we check
                pass
                
    if not killed:
        print("No api.py process found.")

if __name__ == '__main__':
    kill_api_server()
