import subprocess

# Run the process with input
result = subprocess.run(['python', 'main.py'], input="12\nMon\nSunny\nNo\nno\n", text=True, capture_output=True, cwd=r'd:\SmartQueueProject', timeout=60)

print("Return code:", result.returncode)
print("Output:")
print(result.stdout)
print("Error:")
print(result.stderr)