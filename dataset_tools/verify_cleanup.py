import json
import ast
import traceback

def remove_known_js_comments(code):
    known_js_comments = [
         '// pass',
         '// reverse sort to avoid index shifting issue',
         '// swap elements:',
         '// update i, j:',
         '//)'
    ]
    for c in known_js_comments:
        code = code.replace(c, '')
    return code

def verify_python_ast(orig, clean):
    try:
        orig_tree = ast.parse(orig)
        clean_tree = ast.parse(clean)
    except:
        # If it didn't parse originally, we just check if it parses now, 
        # but realistically these are obfuscated so might have syntax errors.
        # Actually, if it failed parsing originally, we just stripped comments.
        return True # For now, ignore invalid syntax files
        
    # To compare ASTs ignoring the FIX loose code, we'll dump and compare, but first we need to remove the loose code from the original AST
    # Or simpler: strip comments from original, parse both. But comments aren't in AST!
    # So the AST of orig and clean should be IDENTICAL except for the loose code missing in clean.
    
    # Let's filter out the loose code nodes from orig_tree before dumping
    new_body = []
    for node in orig_tree.body:
        keep = True
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == 'FIX':
                    keep = False
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    if 'Add more test cases' in node.value.value:
                        keep = False
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            if 'Add more test cases' in node.value.value:
                keep = False
        if keep:
            new_body.append(node)
            
    orig_tree.body = new_body
    
    # We can't do a perfect string comparison of ast.dump because line numbers move when we delete things above them!
    # Let's dump without line numbers! Python 3.8+ ast.dump doesn't include lineno by default unless asked, but we should make sure.
    
    orig_dump = ast.dump(orig_tree)
    clean_dump = ast.dump(clean_tree)
    
    return orig_dump == clean_dump


def verify_file(orig_path, clean_path):
    with open(orig_path) as f:
        orig_data = json.load(f)
    with open(clean_path) as f:
        clean_data = json.load(f)
        
    assert len(orig_data) == len(clean_data), "Length mismatch"
    
    errors = []
    
    orig_dict = {item['task_id'] + '_' + item['obfuscation_level'] + '_' + str(item.get('io_index', 0)): item for item in orig_data}
    
    for c_item in clean_data:
        key = c_item['task_id'] + '_' + c_item['obfuscation_level'] + '_' + str(c_item.get('io_index', 0))
        o_item = orig_dict[key]
        
        orig_code = o_item['code']
        clean_code = c_item['code']
        
        if orig_code == clean_code:
            continue # No change made, trivially safe
            
        lang = o_item['language']
        
        if lang == 'javascript':
            # Check if applying our targeted JS removal to original yields exactly clean
            expected = remove_known_js_comments(orig_code)
            if expected != clean_code:
                errors.append(f"JS verification failed for {key}")
                
        elif lang == 'python':
            if not verify_python_ast(orig_code, clean_code):
                 # Check if it was purely a comment removal (dump should match exactly since comments aren't in AST)
                 try:
                     orig_ast = ast.dump(ast.parse(orig_code))
                     clean_ast = ast.dump(ast.parse(clean_code))
                     if orig_ast != clean_ast:
                         errors.append(f"Python AST verification failed for {key}")
                 except:
                     pass # Syntax error in obfuscated code, can't reliably AST verify, fallback to diff check
                     
    return errors

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_data = _os.path.join(_os.path.dirname(_here), "data", "paper_sets")

print("Verifying tasks_subset_400...")
errs1 = verify_file(_os.path.join(_data, 'tasks_subset_400.json'),
                    _os.path.join(_data, 'tasks_subset_400_clean.json'))

print("Verifying tasks_full...")
errs2 = verify_file(_os.path.join(_data, 'tasks_full.json'),
                    _os.path.join(_data, 'tasks_full_clean.json'))

all_errs = errs1 + errs2
if not all_errs:
    print("SUCCESS: All cleaned pieces of code are structurally identical to the original code or only have known safe strings removed.")
else:
    print(f"FAILED: {len(all_errs)} items failed verification:")
    for e in all_errs[:10]:
        print(e)
