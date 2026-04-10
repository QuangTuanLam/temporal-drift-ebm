import os
import glob

src_dir = r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\GitHub_Release\src"
files = glob.glob(os.path.join(src_dir, "*.py"))

replace_map = {
    r'r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Data_Clean"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))',
    r'"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Data_Clean"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))',
    r'r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Models"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))',
    r'"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Models"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))',
    r'r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Results"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))',
    r'"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Results"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))',
    r'r"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Data_Raw"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))',
    r'"c:\Users\Legion\Desktop\Đức B1\PAPERAGENTS\Data_Raw"': 'os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))'
}

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    modified = False
    for old_str, new_str in replace_map.items():
        if old_str in content:
            content = content.replace(old_str, new_str)
            modified = True

    if modified:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Modified {os.path.basename(file_path)}")

print("Done replacing absolute paths.")
