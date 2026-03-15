import json
import os
import glob
import html

# Category-to-color mapping
COLORS = {
    "literal": "#ffe0b2",      # Light Orange
    "rename": "#e3f2fd",       # Light Blue
    "structural_js": "#ffcdd2", # Light Red
    "structural_py": "#f8bbd0", # Pinkish
    "formatting": "#e1f5fe"    # Pale Blue
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Obfuscation Mapping - {snippet_id}</title>
    <style>
        body {{ font-family: 'Inter', sans-serif; line-height: 1.5; margin: 40px; background: #fdfdfd; }}
        h1 {{ color: #333; }}
        .container {{ display: flex; gap: 20px; }}
        .code-box {{
            flex: 1; border: 1px solid #ddd; border-radius: 8px; overflow: hidden;
            background: #fff; font-family: 'Fira Code', monospace; font-size: 13px;
            display: flex; flex-direction: column;
        }}
        .header {{ background: #f5f5f5; padding: 10px; border-bottom: 1px solid #ddd; font-weight: bold; }}
        .code-wrapper {{
            position: relative;
            padding: 0;
            margin: 0;
            overflow-x: auto;
            background: repeating-linear-gradient(90deg, transparent, transparent 7.8px, rgba(0,0,0,0.03) 7.8px, rgba(0,0,0,0.03) 8.2px);
        }}
        .column-ruler {{
            background: #fafafa;
            color: #ccc;
            font-size: 9px;
            height: 30px;
            border-bottom: 1px solid #eee;
            white-space: pre;
            padding-left: 45px;
            line-height: 12px;
            user-select: none;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        pre {{ margin: 0; padding: 10px 0; display: table; width: 100%; }}
        .line {{ display: table-row; }}
        .line-no {{
            display: table-cell;
            width: 35px;
            text-align: right;
            padding-right: 10px;
            color: #ccc;
            user-select: none;
            border-right: 1px solid #eee;
            background: #fafafa;
        }}
        .line-content {{
            display: table-cell;
            padding-left: 10px;
            white-space: pre;
        }}
        .hl {{ position: relative; border-radius: 2px; padding: 0 2px; }}
        .hl:hover::after {{
            content: attr(data-note);
            position: absolute; bottom: 100%; left: 0;
            background: #333; color: #fff; padding: 4px 8px;
            border-radius: 4px; font-size: 11px; z-index: 10;
            white-space: nowrap; pointer-events: none;
        }}
        {styles}
    </style>
</head>
<body>
    <h1>Standoff Mapping: {snippet_id} ({level})</h1>
    <div class="container">
        <div class="code-box">
            <div class="header">Base (L0)</div>
            {ruler}
            <div class="code-wrapper">
                <pre>{code_l0}</pre>
            </div>
        </div>
        <div class="code-box">
            <div class="header">{level}</div>
            {ruler}
            <div class="code-wrapper">
                <pre>{code_target}</pre>
            </div>
        </div>
    </div>
</body>
</html>
"""

def generate_styles():
    css = ""
    for cat, color in COLORS.items():
        css += f".cat-{cat} {{ background: {color}; border-bottom: 2px solid rgba(0,0,0,0.1); }}\n"
    return css

def generate_column_ruler(width=100):
    tens = ""
    units = ""
    for i in range(width):
        tens += str(i // 10)[-1] if i >= 10 or i == 0 else " "
        units += str(i % 10)
    return f'<div class="column-ruler"><div>{tens}</div><div>{units}</div></div>'

def wrap_with_line_numbers(code_html):
    lines = code_html.split('\n')
    wrapped = ""
    for i, line in enumerate(lines, 1):
        wrapped += f'<div class="line"><div class="line-no">{i}</div><div class="line-content">{line}</div></div>'
    return wrapped

def apply_annotations(code, annotations):
    """Inserts <span class='cat-XXX' data-note='...'> tags into code."""
    lines = [html.escape(l) for l in code.split('\n')]
    
    # Sort annotations by line and column (reversed to insert without breaking indices)
    # We must be careful because we are now escaping first.
    # Actually, it's safer to work on original indices and then escape around the tags, 
    # but that's complex. Let's work on the list of lines.
    
    sorted_anns = sorted(annotations, key=lambda x: (x['span']['start_line'], -x['span']['start_col']))
    
    for ann in sorted_anns:
        span = ann['span']
        sl = span['start_line'] - 1
        if sl < len(lines):
            line = code.split('\n')[sl] # Get unescaped line for indices
            start, end = span['start_col'], span['end_col']
            
            if start < len(line) and end <= len(line):
                note = f"[{ann['label']}] {ann.get('notes', '')}"
                
                # We need to escape the parts individually
                prefix = html.escape(line[:start])
                middle = html.escape(line[start:end])
                suffix = html.escape(line[end:])
                
                tag_start = f'<span class="hl cat-{ann["category"]}" data-note="{html.escape(note)}">'
                tag_end = '</span>'
                
                # This is tricky if multiple annotations on same line. 
                # Since we sorted by -start_col, we should be fine if we replace from right to left?
                # But we are escaping.
                # Let's handle this by keeping a 'line_parts' list or similar.
                pass

    # RE-IMPLEMENTATION of apply_annotations to be robust with escaping and multiple tags
    original_lines = code.split('\n')
    processed_lines = []
    
    for i, line in enumerate(original_lines, 1):
        line_anns = [a for a in annotations if a['span']['start_line'] == i]
        line_anns.sort(key=lambda x: x['span']['start_col'], reverse=True)
        
        # Insert tags from right to left using the original indices
        curr_line = line
        for ann in line_anns:
            start, end = ann['span']['start_col'], ann['span']['end_col']
            note = f"[{ann['label']}] {ann.get('notes', '')}"
            tag_start = f'___TAG_START_{ann["category"]}_{html.escape(note)}___'
            tag_end = '___TAG_END___'
            curr_line = curr_line[:start] + tag_start + curr_line[start:end] + tag_end + curr_line[end:]
        
        # Now escape the line and replace our temporary tags
        safe_line = html.escape(curr_line)
        safe_line = safe_line.replace('___TAG_END___', '</span>')
        # Use regex to replace starts because of the dynamic category and note
        import re
        safe_line = re.sub(r'___TAG_START_([a-z_]+)_(.*?)___', 
                           r'<span class="hl cat-\1" data-note="\2">', safe_line)
        processed_lines.append(safe_line)
        
    return '\n'.join(processed_lines)

def main():
    os.makedirs("viz", exist_ok=True)
    ruler_html = generate_column_ruler(120)
    
    for lang in ["javascript", "python"]:
        out_dir = os.path.join("viz", lang)
        os.makedirs(out_dir, exist_ok=True)
        
        for filepath in glob.glob(f"{lang}/*.json"):
            if "linkage" in filepath: continue
            
            with open(filepath, 'r') as f:
                data = json.load(f)
                
            snippet_id = data['snippet_id']
            level = data['obfuscation_level']
            
            l0_path = f"{lang}/{snippet_id.replace('/', '_')}_L0.json"
            code_l0 = ""
            if os.path.exists(l0_path):
                with open(l0_path, 'r') as f0:
                    code_l0 = json.load(f0)['code']
            
            # Apply annotations and then line numbers
            code_target_hl = apply_annotations(data['code'], data['annotations'])
            code_target_final = wrap_with_line_numbers(code_target_hl)
            
            code_l0_final = wrap_with_line_numbers(html.escape(code_l0))
            
            html_content = HTML_TEMPLATE.format(
                snippet_id=snippet_id,
                level=level,
                code_l0=code_l0_final,
                code_target=code_target_final,
                styles=generate_styles(),
                ruler=ruler_html
            )
            
            viz_name = f"{snippet_id.replace('/', '_')}_{level}.html"
            out_path = os.path.join(out_dir, viz_name)
            with open(out_path, "w") as fv:
                fv.write(html_content)
            print(f"Generated viz: {out_path}")

if __name__ == "__main__":
    main()
