# Standoff Annotations for Code Obfuscation

## 🚀 Quick Start

1. **Launch the Editor**:
   ```bash
   cd annotations/
   python3 api.py
   ```
2. **Open the browser**: Navigate to **http://localhost:8787**
3. **Annotate**: Choose a file, select code, assign labels, and click **Save**.

---

## What This Is

This directory contains **standoff annotations** that map how code changes across 5 obfuscation levels (L0→L3). We have 20 code snippets (10 JavaScript, 10 Python) and each one exists at every level. The annotations document *exactly* what changed and where.

**"Standoff"** means annotations live in separate JSON files — not inline in the code — so we can layer multiple annotations on the same span without modifying the source.

---

## The 5 Obfuscation Levels

| Level | What changes | Names | Structure |
|---|---|---|---|
| **L0** | Nothing — clean source | ✅ Original | ✅ Original |
| **L1** | Hex literals, opaque variable names, minor syntax changes | ❌ `n` → `a`, `s_list` → `var_635c` | ≈ Same (minor: bracket access, comma expr) |
| **L1b** | Misleading semantic names | ❌ `fibfib` → `smoothArea`, `s` → `max_pos` | ✅ Identical to L0 |
| **L2** | Structural: dispatch tables (JS) or state machines (Python) | ✅ Original names kept | ❌ Heavily restructured |
| **L3** | Both: L1 renames + L2 structure | ❌ Opaque names | ❌ Heavily restructured |

> **Key insight:** L1b branches off L0 independently — it's *not* a step between L1 and L2.

---

## How to Annotate a Snippet

### Step 1: Identify Stable Units

A **stable unit** is a chunk of code that you can track across obfuscation levels. It may move, grow, or get renamed, but it's conceptually the same thing.

**Start with the L0 (clean) version.** Read it and break it into units:

| Unit Kind | What to look for | Example |
|---|---|---|
| `function_decl` | The entire function | `const fibfib = (n) => { ... }` |
| `param_list` | The function's parameters | `(n)`, `(s)`, `(lst1, lst2)` |
| `if_guard` | Early-return checks | `if (n == 0) return 0;` |
| `if_branch` | Conditional with branches | `if (...) { ... } else { ... }` |
| `for_loop` | Any loop (for, for-of, while) | `for (let i = 0; i < len; i++)` |
| `nested_loop` | A loop inside another loop | Inner `for j` inside outer `for i` |
| `assignment` | Variable initialization or reassignment | `let len = string.length` |
| `return_stmt` | A return statement | `return s_list.split()` |
| `method_call` | A significant method call | `s_list.append(' ')` |
| `comparison_expr` | A comparison used in a condition | `len % i == 0` |
| `accumulator_update` | An increment/accumulate statement | `p += lst[i] * lst[i]` |
| `list_comprehension` | Python list comprehension | `[x for idx, x in enumerate(lst) if ...]` |
| `dispatch_table_decl` | **L2/L3 only** — object wrapping operators | `const HHlQug = { 'OoYdt': function(x,y) {...} }` |
| `state_dispatch_block` | **L2/L3 only** — one `if state == k:` block | `if state_1578 == 2: ...` |

**Give each unit an ID** (U1, U2, ...) and note its span.

### Step 2: Find the Same Units in the Target Level

Open the obfuscated version (L1, L1b, L2, or L3). Find each stable unit from L0 in the new code. Note:

- **It may have moved** (different line numbers)
- **It may have grown** (wrapped in dispatch calls or state blocks)
- **Names may have changed** (opaque or decoy renames)
- **New units may appear** (dispatch tables, state variables) — mark these with `"introduced_at": "L2"`

### Step 3: Label Each Transformation

For every change you see, pick a label from the taxonomy below and create an annotation.

---

## Obfuscation Labels (Taxonomy v3)

### Literal Transforms

| Label | What it looks like | Example |
|---|---|---|
| `HEX_LITERAL` | A decimal number is now hexadecimal | `2` → `0x2` |
| `BOOL_TRICK` | Boolean replaced by array trick (JS only) | `true` → `!![]`, `false` → `![]` |

### Rename Transforms

| Label | What it looks like | Example |
|---|---|---|
| `RENAME` | Identifier has an opaque, hash-like, or shortened name | `s_list` → `var_635c`, `n` → `a` |
| `ADVERSARIAL_RENAME` | Identifier renamed to a semantically misleading name | `fibfib` → `smoothArea`, `s` → `max_pos` |

### Structural Transforms

| Label | What it looks like | Example |
|---|---|---|
| `DISPATCH_TABLE` | An object wrapping basic operators (JS L2/L3) | `const EnHOIf = { 'hszwT': function(x,y) { return x==y; }, ... }` |
| `DISPATCH_CALL` | Direct operation replaced by dispatch table method call | `n == 0` → `EnHOIf['hszwT'](n, 0x0)` |
| `PROP_ACCESS_BRACKET` | Dot access → bracket access | `a.length` → `a['length']` |
| `COMMA_EXPR` | Separate statements merged into comma expression | `if(a>0 && a<b) { b=a }` → `a>0 && a<b && (b=a)` |
| `IF_TO_LOGICAL_AND` | If-statement replaced by `&&` short-circuiting | `if (cond) { arr.push(x) }` → `cond && arr['push'](x)` |
| `STATE_MACHINE_FLATTEN` | Linear code wrapped in `while state < N: if state == k:` blocks (Py L2/L3) | 5 stmts → `while state_1578 < 5:` with 5 if-blocks |
| `INTRO_STATE_VAR` | New state variable introduced for control flow flattening (Py L2/L3) | `state_1578 = 0` |

---

## JSON Format

Each annotation file follows this structure:

```json
{
  "snippet_id": "JavaScript/63",
  "language": "javascript",
  "obfuscation_level": "L1",
  "base_level": "L0",
  "code": "const fibfib = a => { ... }",

  "stable_units": [
    {
      "unit_id": "U1",
      "kind": "function",
      "description": "fibfib arrow function",
      "span": {"start_line": 1, "start_col": 0, "end_line": 7, "end_col": 2}
    }
  ],

  "annotations": [
    {
      "ann_id": "A1",
      "label": "RENAME",
      "category": "rename",
      "unit_id": "U1",
      "span": {"start_line": 1, "start_col": 15, "end_line": 1, "end_col": 16},
      "base_ref": {
        "level": "L0",
        "span": {"start_line": 2, "start_col": 17, "end_line": 2, "end_col": 18}
      },
      "notes": "n → a"
    }
  ]
}
```

### Span format

All spans use:
- **`start_line`**: start line (1-indexed)
- **`start_col`**: start column (0-indexed)
- **`end_line`**: end line (1-indexed)
- **`end_col`**: end column (0-indexed, **exclusive** — the char at `end_col` is NOT included)

### Fields

| Field | Required | Description |
|---|---|---|
| `unit_id` | Yes | Which stable unit this annotation belongs to |
| `label` | Yes | One of the 17 labels above |
| `category` | Yes | `literal`, `rename`, `structural_js`, `structural_py`, or `formatting` |
| `span` | Yes | Where the change is in the *obfuscated* code |
| `base_ref` | Optional | Where the *original* code was in L0 (for mapping) |
| `notes` | Optional | Free-text description of the change |
| `introduced_at` | Optional | For units that only exist at L2+ (e.g., dispatch tables) |

---

## Annotator Workflow

### For each of the 20 snippets:

```
1. Open the L0 code. Read it. Break it into stable units (U1, U2, ...).

2. For each obfuscated level (L1, L1b, L2, L3):
   a. Open the obfuscated code side-by-side with L0.
   b. Find each L0 stable unit in the obfuscated version. Record its new span.
   c. Note any NEW units (dispatch tables, state variables). Mark as introduced_at.
   d. For every change, create an annotation with:
      - A label from the taxonomy
      - The span in the obfuscated code
      - Optionally, the base_ref span from L0
      - A notes field describing the change

3. Create a linkage file mapping all units across all 5 levels.
```

### What to annotate first (priority order):

1. **Function-level renames** (FN_RENAME_DECOY) — one annotation, high impact
2. **Parameter renames** — one annotation per param
3. **Variable renames** — one annotation per unique variable (not per occurrence)
4. **Structural transforms** — DISPATCH_TABLE, STATE_MACHINE_FLATTEN
5. **Dispatch calls** — each place an operator is replaced by a method call
6. **Hex literals** — each occurrence
7. **Formatting** — only note significant changes (not every whitespace diff)

---

## Worked Examples

See `examples/` for two fully annotated snippets:

| Snippet | Language | Files |
|---|---|---|
| **JavaScript/63** (fibfib) | JS | `JS_63_L0.json` through `JS_63_L3.json` + `JS_63_linkage.json` |
| **Python/101** (string splitter) | Python | `Py_101_L0.json` through `Py_101_L3.json` + `Py_101_linkage.json` |

**Start by reading through JS_63 to see how the same function transforms across levels:**

1. **L0 → L1**: Parameter `n` → `a`, all numbers become hex (`0x0`, `0x1`), semicolons added
2. **L0 → L1b**: Function renamed `fibfib` → `smoothArea`, param `n` → `_lastNSecs`, *nothing else changes*
3. **L0 → L2**: 8-method dispatch table `EnHOIf` inserted, all operators routed through it, names preserved
4. **L0 → L3**: Dispatch table *and* renames combined — the hardest to read

---

## Annotator's Guidebook: Walkthrough of Python/101

This section walks through the full decision process for annotating **Python/101** (a comma→space string splitter) from scratch, level by level. Follow along to see *why* each annotation was made.

### Phase 1: Read L0 and Define Stable Units

Here's the clean original:

```python
#  1 | def myFunct(s):
#  2 |
#  3 |     if not s:
#  4 |
#  5 |         return []
#  6 |
#  7 |     s_list = []
#  8 |
#  9 |     for letter in s:
# 10 |
# 11 |         if letter == ',':
# 12 |
# 13 |             s_list.append(' ')
# 14 |
# 15 |         else:
# 16 |
# 17 |             s_list.append(letter)
# 18 |
# 19 |     s_list = ''.join(s_list)
# 20 |
# 21 |     return s_list.split()
```

**My thought process:**

> I read the function top-to-bottom and ask: "what are the *conceptual chunks* I'd explain to someone?"
>
> 1. The function declaration with its parameter — **U1** `function_decl`, **U2** `param_list`
> 2. The empty-string guard at the top — **U3** `if_guard`
> 3. Initializing the accumulator list — **U4** `assignment`
> 4. The main loop iterating over characters — **U5** `for_loop`
> 5. Inside the loop: the if/else that replaces commas — **U5a** `if_branch` (nested inside U5)
> 6. Joining the list back into a string — **U6** `assignment`
> 7. Splitting and returning — **U7** `return_stmt`

> **Decision: Do I need U5a separately from U5?** Yes — the if/else is the *core logic* of the function. When I look at obfuscated versions, I want to verify this specific conditional is preserved.

> **Decision: Do I track individual `.append()` calls?** No — they're inside U5a and aren't interesting on their own. If an obfuscation changed how `.append` works, I'd annotate it on U5a's span.

**Result:** 8 stable units defined. Zero annotations (L0 is the baseline).

---

### Phase 2: Annotate L1 (Opaque Renames)

```python
#  1 | def myFunct(var_bc5a):
#  7 |     var_635c = []
#  9 |     for var_40fa in var_bc5a:
# 11 |         if var_40fa == ',':
# 13 |             var_635c.append(' ')
# 17 |              var_635c.append(var_40fa)
# 19 |     var_635c = ''.join(var_635c)
# 21 |     return var_635c.split()
```

**My thought process scanning for changes:**

> I immediately notice three things:
>
> 1. `s` → `var_bc5a` in the parameter. That's `PARAM_RENAME_OPAQUE`.
> 2. `s_list` → `var_635c` everywhere. That's `VAR_RENAME_OPAQUE`.
> 3. `letter` → `var_40fa` in the loop. Also `VAR_RENAME_OPAQUE`.
>
> **Everything else is identical.** Same structure, same line count, same logic. The function name `myFunct` is preserved.

> **Decision: One annotation per *unique* rename, or one per *occurrence*?** I go with one annotation per unique variable, pointing to the first/defining occurrence. The annotation's span is where the variable is *defined* (parameter list, assignment, loop header), not every place it's used. Tracking every usage would create dozens of noisy annotations without new information.

> **Decision: Is the extra space on line 17 (`var_635c.append`) worth annotating as `WHITESPACE_STRIP`?** No — it's trivial and doesn't meaningfully affect comprehension.

**Result:** 3 annotations. Simple level.

---

### Phase 3: Annotate L1b (Decoy Renames)

```python
#  1 | def password_reset_email_context(max_pos):
#  7 |     exclude_dirs = []
#  9 |     for id_del in max_pos:
# 11 |         if id_del == ',':
# 13 |             exclude_dirs.append(' ')
# 17 |             exclude_dirs.append(id_del)
# 19 |     exclude_dirs = ''.join(exclude_dirs)
# 21 |     return exclude_dirs.split()
```

**My thought process:**

> The structure is **identical** to L0. Every line maps 1:1. But the names are all *wrong on purpose*:
>
> 1. `myFunct` → `password_reset_email_context` — this strongly implies email/auth functionality. That's `FN_RENAME_DECOY`.
> 2. `s` → `max_pos` — implies a numeric limit. `PARAM_RENAME_DECOY`.
> 3. `s_list` → `exclude_dirs` — implies filesystem filtering. `VAR_RENAME_DECOY`.
> 4. `letter` → `id_del` — implies deletion by ID. `VAR_RENAME_DECOY`.

> **Key distinction from L1:** These aren't random hashes — they're *real-looking names from other domains*. The label is `_DECOY` not `_OPAQUE`. This matters because decoy names can actively mislead a reader (or model) into thinking the function does something completely different.

> **Decision: Is `FN_NAME_KEPT` needed here?** No — that label is for when we want to note that a name *survived* structural obfuscation (L2). Here the function name actively changed.

**Result:** 4 annotations. All renames, all decoys.

---

### Phase 4: Annotate L2 (State-Machine Flatten)

This is the hardest level. Here's the full transformed code:

```python
#  1 | def myFunct(s):                    # ← names preserved!
#  3 |     state_1578 = 0                 # ← NEW: state variable
#  5 |     while state_1578 < 5:          # ← NEW: dispatcher loop
#  7 |         if state_1578 == 0:        # ← state 0 = old lines 3-5
#  9 |             if not s:
# 11 |                 return []
# 13 |             state_1578 += 1
# 15 |         if state_1578 == 1:        # ← state 1 = old line 7
# 17 |             s_list = []
# 19 |             state_1578 += 1
# 21 |         if state_1578 == 2:        # ← state 2 = old lines 9-17
# 23 |             for letter in s:
# 25 |                 if letter == ',':
# 27 |                     s_list.append(' ')
# 29 |                 else:
# 31 |                     s_list.append(letter)
# 33 |             state_1578 += 1
# 35 |         if state_1578 == 3:        # ← state 3 = old line 19
# 37 |             s_list = ''.join(s_list)
# 39 |             state_1578 += 1
# 41 |         if state_1578 == 4:        # ← state 4 = old line 21
# 43 |             return s_list.split()
# 45 |             state_1578 += 1        # ← dead code after return
```

**My thought process:**

> First, I check the names: `myFunct`, `s`, `s_list`, `letter` — **all original names preserved**. I note this with `FN_NAME_KEPT` on U1.
>
> Now the structure. The entire function body has been wrapped in a state machine:
> - A new variable `state_1578 = 0` was introduced → `INTRO_STATE_VAR`
> - A `while state_1578 < 5:` loop wraps everything → `STATE_MACHINE_FLATTEN`
> - Each original "chunk" of code is now inside an `if state_1578 == k:` block
>
> I need to map each L0 stable unit to its new home:

> | L0 Unit | L0 Lines | L2 Location | What happened |
> |---|---|---|---|
> | U3 (if guard) | 3–5 | State 0, lines 7–13 | Wrapped in `if state == 0:`, with `state += 1` appended |
> | U4 (assignment) | 7 | State 1, lines 15–19 | Same thing, one-liner in its own state block |
> | U5 (for loop) | 9–17 | State 2, lines 21–33 | Loop body identical, just indented deeper |
> | U6 (join) | 19 | State 3, lines 35–39 | One-liner in its own state block |
> | U7 (return) | 21 | State 4, lines 41–45 | Return + dead `state += 1` after it |

> **Decision: Do I annotate each state block individually?** Yes — each one maps to a specific L0 unit, and I want to record which L0 unit went to which state. I create a `STATE_MACHINE_FLATTEN` annotation for each block, using `base_ref` to point back to L0.

> **Decision: The `state += 1` after `return` on line 45 — is that its own annotation?** No — it's part of the state-machine boilerplate. It's dead code (unreachable after `return`). I mention it in the notes of U7's annotation.

> **Decision: Should I change unit kinds from L0?** Yes — at L2, U3 through U7 are now `state_dispatch_block` instead of their L0 kinds. The *kind* describes what the unit looks like in *this* level. I also add two new units: `U_STATE` (the state variable) and `U_WHILE` (the dispatcher loop).

**Result:** 8 annotations. 1 `INTRO_STATE_VAR`, 1 overall `STATE_MACHINE_FLATTEN`, 5 per-block `STATE_MACHINE_FLATTEN` with base refs, 1 `FN_NAME_KEPT`.

---

### Phase 5: Annotate L3 (Combined)

```python
#  1 | def myFunct(var_bc5a):             # ← opaque param rename
#  3 |     state_2444 = 0                 # ← different state ID than L2!
#  5 |     while state_2444 < 5:
#  7 |         if state_2444 == 0:
#  9 |             if not var_bc5a:       # ← renamed
# 17 |             var_635c = []          # ← renamed
# 23 |             for var_40fa in var_bc5a:  # ← renamed
```

**My thought process:**

> L3 is conceptually L1 + L2 merged. I can verify this by checking:
> - **Structure:** Same 5-state while/if pattern as L2 ✓
> - **Names:** Same opaque renames as L1 (var_bc5a, var_635c, var_40fa) ✓
> - **State variable:** Different ID (`state_2444` vs L2's `state_1578`) — the obfuscator generates a fresh random ID each time

> I annotate:
> 1. `PARAM_RENAME_OPAQUE`: s → var_bc5a (same as L1)
> 2. `VAR_RENAME_OPAQUE` × 2: s_list → var_635c, letter → var_40fa (same as L1)
> 3. `INTRO_STATE_VAR`: state_2444 = 0
> 4. `STATE_MACHINE_FLATTEN`: overall + per-block (same as L2, but fewer since I don't repeat every block)

> **Decision: Do I reference L1 or L2 renames?** No — all `base_ref` always points to **L0**. L3 is compared against L0, not against L1 or L2.

> **Decision: The state variable has a different number (2444 vs 1578). Is that an annotation?** No — the random suffix is incidental to the obfuscation tool, not a meaningful transform. I mention it in the notes.

**Result:** 7 annotations. Combination of L1 renames and L2 structure.

---

### Phase 6: Create the Linkage File

The linkage maps each unit across all 5 levels. For each unit, I record:
- The span at each level (where the code lives)
- The transforms applied at each transition (L0→L1, L0→L1b, L0→L2, L0→L3)

Example for U5 (the for-loop):

```json
{
  "unit_id": "U5",
  "kind": "for_loop",
  "description": "Character iteration loop",
  "spans": {
    "L0":  {"start_line": 9, "start_col": 4, "end_line": 17, "end_col": 38},
    "L1":  {"start_line": 9, "start_col": 4, "end_line": 17, "end_col": 41},
    "L1b": {"start_line": 9, "start_col": 4, "end_line": 17, "end_col": 41},
    "L2":  {"start_line": 21, "start_col": 8, "end_line": 33, "end_col": 30},
    "L3":  {"start_line": 21, "start_col": 8, "end_line": 33, "end_col": 30}
  },
  "transforms": {
    "L0→L1":  ["VAR_RENAME_OPAQUE"],
    "L0→L1b": ["VAR_RENAME_DECOY"],
    "L0→L2":  ["STATE_MACHINE_FLATTEN"],
    "L0→L3":  ["STATE_MACHINE_FLATTEN", "VAR_RENAME_OPAQUE"]
  }
}
```

> Notice: at L0, L1, L1b the loop starts at line 9. At L2 and L3 it starts at line 21 — because 12 lines of state-machine boilerplate were added before it.

---

### Summary of Decisions

| Decision | Rule of Thumb |
|---|---|
| How many stable units? | One per conceptual chunk you'd explain. Nest only when the inner logic is interesting (like the if/else inside a loop). |
| One annotation per rename occurrence? | No — one per unique variable, at its *defining* site. |
| Unit kind changes across levels? | Yes — describe what the unit looks like *in this level* (e.g., `for_loop` at L0 → `state_dispatch_block` at L2). |
| `base_ref` points to which level? | Always L0. Never L1 or L2. |
| Dead code (unreachable `state += 1`)? | Mention in notes, don't create a separate annotation. |
| Trivial whitespace diffs? | Skip unless they're systematic (e.g., all blank lines removed). |
| `FN_NAME_KEPT` needed? | Only at L2 where structure changes but names survive — it's a notable *absence* of obfuscation. |

---

## File Organization

```
annotations/
├── README.md              ← you are here
├── taxonomy.json           ← label definitions
├── schema.json             ← JSON Schema for validation
├── annotate.py             ← auto-detection helper (run with --all)
├── visualize.py            ← generates HTML diff views
├── javascript/             ← draft annotations for 10 JS snippets × 5 levels
├── python/                 ← draft annotations for 10 Python snippets × 5 levels
├── examples/               ← fully worked examples (JS/63 + Py/101)
└── viz/                    ← generated HTML visualizations (by language)
    ├── javascript/
    └── python/
```

## 🛠️ Environment Setup

No complex setup or virtual environments are required. This project uses only the Python **standard library**.

1. **Prerequisites**: [Python 3.8+](https://www.python.org/downloads/)
2. **Installation**:
   ```bash
   # Clone the repository
   git clone <repo_url>
   cd annotations/
   ```

## 📝 The Interactive Editor

We provide a self-contained, browser-based editor for high-precision standoff annotation.

### Features
- **Side-by-Side View**: Compare L0 (original) and Target (obfuscated) code with synced column rulers.
- **Precision Selection**: Click-and-drag to select any span (to the character).
- **Smart Suggestions**: Auto-detects `HEX_LITERAL`, `VAR_RENAME_OPAQUE`, etc., based on your selection.
- **Unit Management**: Create stable units inline (e.g., `function_decl`, `for_loop`) and link annotations to them.
- **Shortcuts**:
  - `Ctrl + S`: Save JSON to disk
  - `Ctrl + Z`: Undo last action
  - `Enter`: Add annotation (when selection is active)
  - `?`: Open the Help/Reference modal

## 📊 Visualizations

To generate static HTML diff views for external review:

```bash
# Generate HTML visualizations in viz/
python3 visualize.py
```

The output will be organized into `viz/javascript/` and `viz/python/`.

## 🤖 Automated Drafts

To pre-populate new files with basic annotations (literals and renames):

```bash
python3 annotate.py --all
```
*Note: Automated drafts miss structural changes (L2/L3 state machines/dispatch tables) and require manual review.*
