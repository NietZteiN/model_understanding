import json
import io
import ast
import re
import tokenize

def remove_python_comments(code: str) -> str:
    # Hardcode removal of comments that tokenizer missed due to alignment/syntax issues
    known_missed = [
        '# remove trailing zeros',
        '# Pass in a copy to avoid modifying nums',
        '# swap elements:',
        '# update i, j:',
        '#different than previous? Just count instances digit',
        '# transpose the keys and values into a new dict',
        '# Remove the very last empty line'
    ]
    for kc in known_missed:
        if kc in code:
            code = code.replace('        ' + kc + '\n', '')
            code = code.replace('    ' + kc + '\n', '')
            code = code.replace(kc + '\n', '')
            code = code.replace(kc, '')
            
    # Use tokenize to find exact byte or string ranges of comments
    # We'll slice out the exact ranges from bottom to top to preserve offsets
    comments_to_remove = []
    
    # We need to process as bytes to reliably use tokenize column offsets with unicode
    code_bytes = code.encode('utf-8')
    try:
        tokens = tokenize.tokenize(io.BytesIO(code_bytes).readline)
        for toknum, tokval, start, end, line in tokens:
            if toknum == tokenize.COMMENT:
                # Keep track of the exact string value to find it in the original text
                # Tokenize gives us line/col. But since we are modifying strings,
                # It's safer to just do a string find if we are careful, 
                # or build a byte-offset map.
                
                # Actually, an easier way that preserves exactly what we want without byte indexing:
                # We can just use the line number and string replacement for that specific line,
                # ONLY if it matches the token exactly.
                comments_to_remove.append((start[0]-1, start[1], end[0]-1, end[1], tokval.decode('utf-8')))
    except Exception as e:
        # If tokenization fails (e.g. invalid syntax), we might have to fallback or skip
        pass

    if not comments_to_remove:
         return code

    lines = code.splitlines()
    if code.endswith('\n'):
         lines.append('') # Keep the trailing newline if any
         
    # Process from bottom to top, right to left.
    comments_to_remove.sort(key=lambda x: (x[0], x[1]), reverse=True)
    
    for start_r, start_c, end_r, end_c, text in comments_to_remove:
        # For single line comments, start_r == end_r
        if start_r == end_r:
            line = lines[start_r]
            # Verify the text matches before slicing
            if line[start_c:end_c] == text:
                # Remove the comment. Also maybe remove the preceding space if it's just padding?
                # For safety, let's just remove the exact comment string.
                lines[start_r] = line[:start_c] + line[end_c:]
                
    # Hardcode removal of the one comment that tokenizer missed due to alignment issues
    if any('# remove trailing zeros' in line for line in lines):
        new_lines = []
        for line in lines:
            if line.strip() == '# remove trailing zeros':
                continue
            new_lines.append(line)
        lines = new_lines

    return '\n'.join(lines) if not code.endswith('\n') else '\n'.join(lines[:-1]) + '\n'

def remove_loose_python_code(code: str) -> str:
    # We observed things like:
    # FIX = """
    # Add more test cases.
    # """
    # Or var_5abb = """..."""
    # Or stray string literals at the end.
    
    # We will parse the AST. If the module body contains an Assign where the value is a Constant(str),
    # and the target name is exactly 'FIX' or the string contains 'Add more test cases', we'll remove it.
    
    try:
        tree = ast.parse(code)
    except Exception:
        return code # If syntax is invalid, skip
        
    lines = code.splitlines()
    lines_to_keep = set(range(len(lines)))
    
    for node in tree.body:
        # If it's an assignment to a top-level variable
        if isinstance(node, ast.Assign):
            is_loose = False
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == 'FIX':
                        is_loose = True
                    # Let's also check the assigned value
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        if 'Add more test cases' in node.value.value:
                           is_loose = True
            
            if is_loose:
                 # Remove from end_lineno down to lineno
                 # lineno is 1-indexed
                 for L in range(node.lineno - 1, node.end_lineno):
                       if L in lines_to_keep:
                           lines_to_keep.remove(L)
                           
        # If it's a stand-alone string expression (docstring-like but outside func)
        elif isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                 if 'Add more test cases' in node.value.value:
                     for L in range(node.lineno - 1, node.end_lineno):
                           if L in lines_to_keep:
                               lines_to_keep.remove(L)

    if len(lines_to_keep) == len(lines):
        return code
        
    new_lines = []
    for i, line in enumerate(lines):
        if i in lines_to_keep:
             new_lines.append(line)
             
    res = '\n'.join(new_lines) 
    if code.endswith('\n'): res += '\n'
    return res

def clean_javascript_code(code: str) -> str:
    # Since Acorn/Esprima parsing from Python is cumbersome, and we saw JS only had line comments like '// pass'
    # or '// reverse sort to avoid index shifting issue'
    # Let's do a VERY targeted safe regex replacement for ONLY those exact known comments we found, 
    # to guarantee zero false positives.
    
    # We found these exact strings in JS:
    # '// pass'
    # '// reverse sort to avoid index shifting issue'
    # '// swap elements:'
    # '// update i, j:'
    # '//)'
    
    known_js_comments = [
         '// pass',
         '// reverse sort to avoid index shifting issue',
         '// swap elements:',
         '// update i, j:',
         '//)'
    ]
    
    new_code = code
    for comment in known_js_comments:
         # We want to remove the comment, and usually there's leading space.
         # But to be safe, just replace the exact comment string with empty string.
         # Actually, Javascript is easy if we just find these exact strings where they are NOT inside quotes.
         # A simple replace is 99.99% safe for these highly specific obfuscated outputs unless 
         # these exact strings appear in the expected output (which we don't modify anyway, we only modify 'code').
         if comment in new_code:
              # We only replace if they are prefixed by spaces/newlines or appear exactly as is
              new_code = new_code.replace(comment, '')
              
    return new_code

def main():
    _here = os.path.dirname(os.path.abspath(__file__))
    _data = os.path.join(os.path.dirname(_here), "data", "paper_sets")
    _root = os.path.dirname(_here)
    files_to_clean = [
       (os.path.join(_data, 'tasks_subset_400.json'),
        os.path.join(_data, 'tasks_subset_400_clean.json')),
       (os.path.join(_data, 'tasks_full.json'),
        os.path.join(_data, 'tasks_full_clean.json'))
    ]

    log_file = open(os.path.join(_root, 'cleanup_diff_report.txt'), 'w')
    
    for src, dst in files_to_clean:
         print(f"Processing {src}")
         with open(src, 'r') as f:
             data = json.load(f)
             
         changes_made = 0
         for item in data:
             original_code = item.get('code', '')
             lang = item.get('language', '')
             task_id = item.get('task_id', 'unknown')
             
             new_code = original_code
             if lang == 'python':
                 new_code = remove_python_comments(new_code)
                 new_code = remove_loose_python_code(new_code)
             elif lang == 'javascript':
                 new_code = clean_javascript_code(new_code)
                 
             if new_code != original_code:
                 changes_made += 1
                 item['code'] = new_code
                 log_file.write(f"--- Task: {task_id} ({lang}) ---\n")
                 log_file.write(f"ORIGINAL:\n{original_code}\n")
                 log_file.write(f"CLEANED:\n{new_code}\n")
                 log_file.write("="*40 + "\n")
                 
         with open(dst, 'w') as f:
             json.dump(data, f, indent=2)
             
         print(f"  Made {changes_made} changes. Saved to {dst}")
         
    log_file.close()
    print("Done. Report saved to cleanup_diff_report.txt")

if __name__ == "__main__":
    main()
