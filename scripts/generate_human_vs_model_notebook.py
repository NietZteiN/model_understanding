"""Generate the Human vs Model comparison R notebook."""
import json
import os

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": [src]}

def code(src):
    return {"cell_type": "code", "metadata": {}, "source": [src],
            "execution_count": None, "outputs": []}

cells = []

# ═══════════════════════════════════════════════════════════════════════════
# TITLE
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"# Human vs Model: Side-by-Side Comparison Analysis\n"
"\n"
"Comparing human participant performance (50 participants, 98 tasks) with 8 LLMs on\n"
"the same code I/O prediction tasks across 5 obfuscation levels (L0-L3).\n"
"\n"
"**Data sources:**\n"
"- Human responses: `R/new_verify_table.RData` (600 responses, 50 participants, proficiency data)\n"
"- Model results: `humanexp_*/processed/all_results.csv` (9 experiment folders, 8 unique models)\n"
"- Code complexity: `R/final_code_metrics.csv` (15 metrics per task)\n"
"\n"
"**Join key:** `Language/snippet_id_ObfLevel` (e.g. `JavaScript/136_L0`) -- 98 tasks shared between human and model data."
))

# ═══════════════════════════════════════════════════════════════════════════
# L.0 SETUP
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md("## L.0: Setup & Data Loading"))

cells.append(code(
'library(tidyverse)\n'
'library(corrplot)\n'
'\n'
'theme_set(theme_minimal(base_size = 12))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)\n'
'\n'
'RESULTS_DIR <- "./results"\n'
'R_DIR <- "./R"\n'
'OBF_LEVELS <- c("L0", "L1", "L1b", "L2", "L3")\n'
'\n'
'MODEL_META <- tibble::tribble(\n'
'  ~model_name,                    ~display_name,      ~model_type,  ~size_cat, ~size_B,\n'
'  "phi-4-mini-flash-reasoning",   "Phi-4 Mini",       "Reasoning",  "Medium",  3.8,\n'
'  "qwen3-0.6b",                   "Qwen3-0.6B",       "Reasoning",  "Small",   0.6,\n'
'  "smollm3-3b",                   "SmolLM3-3B",       "Reasoning",  "Medium",  3.0,\n'
'  "deepseek-r1-distill-qwen-7b",  "DS-R1-7B",         "Reasoning",  "Large",   7.0,\n'
'  "deepseek-coder-6.7b",          "DS-Coder-6.7B",    "Coder",      "Large",   6.7,\n'
'  "codellama-7b",                 "CodeLlama-7B",     "Coder",      "Large",   7.0,\n'
'  "qwen-7b",                      "Qwen2.5-7B-Inst",  "Instruct",   "Large",   7.0,\n'
'  "llama-3.1-8b-instruct",        "Llama-3.1-8B",     "Instruct",   "Large",   8.0\n'
')\n'
'\n'
'EXP_COLORS  <- c("Beginner" = "#e41a1c", "Intermediate" = "#377eb8", "Expert" = "#4daf4a")\n'
'TYPE_COLORS <- c("Reasoning" = "#984ea3", "Coder" = "#ff7f00", "Instruct" = "#a65628", "Human" = "#222222")\n'
'SIZE_SHAPES <- c("Small" = 15, "Medium" = 17, "Large" = 19)'
))

# ═══════════════════════════════════════════════════════════════════════════
# LOAD HUMAN DATA
# ═══════════════════════════════════════════════════════════════════════════
cells.append(code(
'load(file.path(R_DIR, "new_verify_table.RData"))\n'
'\n'
'human_df <- verify_table %>%\n'
'  mutate(\n'
'    language   = str_extract(question_tag, "^[^/]+"),\n'
'    snippet_id = str_extract(question_tag, "(?<=/)[0-9]+"),\n'
'    obf_level  = factor(str_extract(question_tag, "L[0-9a-z]+$"), levels = OBF_LEVELS),\n'
'    is_correct = tolower(manual_status) == "correct",\n'
'    task_key   = question_tag\n'
'  ) %>%\n'
'  left_join(proficiency_table, by = "netid") %>%\n'
'  mutate(\n'
'    relevant_exp = ifelse(language == "JavaScript", JavaScriptExp, PythonExp),\n'
'    exp_label = factor(\n'
'      case_when(relevant_exp == 1 ~ "Beginner",\n'
'                relevant_exp == 2 ~ "Intermediate",\n'
'                relevant_exp == 3 ~ "Expert"),\n'
'      levels = c("Beginner", "Intermediate", "Expert"))\n'
'  )\n'
'\n'
'human_task_acc <- human_df %>%\n'
'  group_by(task_key, language, snippet_id, obf_level) %>%\n'
'  summarise(human_accuracy = mean(is_correct), human_n = n(), .groups = "drop")\n'
'\n'
'human_exp_acc <- human_df %>%\n'
'  group_by(task_key, language, snippet_id, obf_level, exp_label) %>%\n'
'  summarise(accuracy = mean(is_correct), n = n(), .groups = "drop")\n'
'\n'
'cat("Human data:", nrow(human_df), "responses,",\n'
'    n_distinct(human_df$task_key), "tasks,",\n'
'    n_distinct(human_df$netid), "participants\\n")\n'
'cat("Experience distribution:\\n")\n'
'print(table(human_df$exp_label))\n'
'cat("\\nOverall accuracy:", round(mean(human_df$is_correct) * 100, 1), "%\\n")'
))

# ═══════════════════════════════════════════════════════════════════════════
# LOAD MODEL DATA
# ═══════════════════════════════════════════════════════════════════════════
cells.append(code(
'HUMANEXP_FOLDERS <- c(\n'
'  "humanexp_phi4", "humanexp_qwen3_0.6b", "humanexp_qwen2.5-7b-instruct",\n'
'  "humanexp_smollm3", "humanexp_v2_20260227", "variety_sweep_v1",\n'
'  "humanexp_deepseek6.7b", "humanexp_codellama7b", "humanexp_llama-3.1-8b-instruct"\n'
')\n'
'\n'
'model_dfs <- list()\n'
'for (folder in HUMANEXP_FOLDERS) {\n'
'  csv_path <- file.path(RESULTS_DIR, folder, "processed", "all_results.csv")\n'
'  if (file.exists(csv_path)) {\n'
'    df <- read_csv(csv_path, show_col_types = FALSE) %>%\n'
'      mutate(\n'
'        correct  = tolower(as.character(correct)) == "true",\n'
'        task_key = paste0(task_id, "_", obfuscation_level)\n'
'      )\n'
'    model_dfs[[folder]] <- df\n'
'    cat("Loaded", folder, ":", nrow(df), "rows | model:", unique(df$model), "\\n")\n'
'  } else {\n'
'    cat("MISSING:", csv_path, "\\n")\n'
'  }\n'
'}\n'
'\n'
'model_df <- bind_rows(model_dfs) %>%\n'
'  left_join(MODEL_META, by = c("model" = "model_name"))\n'
'\n'
'cat("\\nTotal model rows:", nrow(model_df),\n'
'    "| Unique models:", n_distinct(model_df$model),\n'
'    "| Shared tasks:", n_distinct(intersect(model_df$task_key, human_task_acc$task_key)), "\\n")'
))

# ═══════════════════════════════════════════════════════════════════════════
# BUILD JOINED TABLE
# ═══════════════════════════════════════════════════════════════════════════
cells.append(code(
'model_baseline_acc <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(task_key, model, display_name, model_type, size_cat, size_B) %>%\n'
'  summarise(model_accuracy = mean(correct, na.rm = TRUE), .groups = "drop")\n'
'\n'
'model_wide <- model_baseline_acc %>%\n'
'  select(task_key, display_name, model_accuracy) %>%\n'
'  pivot_wider(names_from = display_name, values_from = model_accuracy, values_fn = mean)\n'
'\n'
'code_metrics <- read_csv(file.path(R_DIR, "final_code_metrics.csv"), show_col_types = FALSE) %>%\n'
'  mutate(task_key = paste0(language, "/", snippet_id, "_", level)) %>%\n'
'  select(task_key, code_chars, line_count, cyclomatic_complexity,\n'
'         halstead_volume, halstead_difficulty, halstead_effort,\n'
'         maintainability_index, max_nesting_depth, avg_identifier_len, cognitive_complexity)\n'
'\n'
'joined <- human_task_acc %>%\n'
'  left_join(model_wide, by = "task_key") %>%\n'
'  left_join(code_metrics, by = "task_key")\n'
'\n'
'cat("Joined master table:", nrow(joined), "tasks x", ncol(joined), "columns\\n")\n'
'cat("Model columns:", paste(names(model_wide)[-1], collapse = ", "), "\\n")\n'
'head(joined, 5)'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.1: SIDE-BY-SIDE ACCURACY
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.1: Side-by-Side Accuracy Comparison\n"
"\n"
"Comparing overall accuracy between humans and each model (BASELINE condition)."
))

# Overall accuracy bar chart
cells.append(code(
'human_overall <- tibble(\n'
'  agent = "Human (all)", accuracy = mean(human_df$is_correct),\n'
'  agent_type = "Human", size_cat = NA_character_\n'
')\n'
'\n'
'model_overall <- model_baseline_acc %>%\n'
'  group_by(display_name, model_type, size_cat) %>%\n'
'  summarise(accuracy = mean(model_accuracy, na.rm = TRUE), .groups = "drop") %>%\n'
'  rename(agent = display_name, agent_type = model_type)\n'
'\n'
'all_agents <- bind_rows(human_overall, model_overall) %>%\n'
'  mutate(agent = fct_reorder(agent, accuracy))\n'
'\n'
'ggplot(all_agents, aes(x = agent, y = accuracy * 100, fill = agent_type)) +\n'
'  geom_col(width = 0.7) +\n'
'  geom_text(aes(label = sprintf("%.1f%%", accuracy * 100)), hjust = -0.1, size = 3.5) +\n'
'  coord_flip(ylim = c(0, 100)) +\n'
'  scale_fill_manual(values = c(TYPE_COLORS, "Human" = "#222222")) +\n'
'  labs(title = "Overall Accuracy: Human vs Models (BASELINE)",\n'
'       x = NULL, y = "Accuracy (%)", fill = "Type") +\n'
'  theme(legend.position = "bottom")'
))

# Degradation curves
cells.append(code(
'human_by_level <- human_df %>%\n'
'  group_by(obf_level) %>%\n'
'  summarise(accuracy = mean(is_correct), .groups = "drop") %>%\n'
'  mutate(agent = "Human (all)", agent_type = "Human")\n'
'\n'
'model_by_level <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(obf_level = factor(obfuscation_level, levels = OBF_LEVELS), display_name, model_type) %>%\n'
'  summarise(accuracy = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'  rename(agent = display_name, agent_type = model_type)\n'
'\n'
'combined_levels <- bind_rows(human_by_level, model_by_level)\n'
'\n'
'ggplot(combined_levels, aes(x = obf_level, y = accuracy * 100, color = agent, group = agent)) +\n'
'  geom_line(aes(linewidth = ifelse(agent == "Human (all)", 1.8, 0.6))) +\n'
'  geom_point(aes(size = ifelse(agent == "Human (all)", 4, 2))) +\n'
'  scale_linewidth_identity() + scale_size_identity() +\n'
'  labs(title = "Accuracy Degradation: Human vs Models across Obfuscation Levels",\n'
'       x = "Obfuscation Level", y = "Accuracy (%)", color = "Agent") +\n'
'  theme(legend.position = "right")'
))

# Faceted by language
cells.append(code(
'human_lang_level <- human_df %>%\n'
'  group_by(language, obf_level) %>%\n'
'  summarise(accuracy = mean(is_correct), .groups = "drop") %>%\n'
'  mutate(agent = "Human (all)", agent_type = "Human")\n'
'\n'
'model_lang_level <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  mutate(language = str_to_title(language),\n'
'         obf_level = factor(obfuscation_level, levels = OBF_LEVELS)) %>%\n'
'  group_by(language, obf_level, display_name, model_type) %>%\n'
'  summarise(accuracy = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'  rename(agent = display_name, agent_type = model_type)\n'
'\n'
'combined_lang <- bind_rows(human_lang_level, model_lang_level)\n'
'\n'
'ggplot(combined_lang, aes(x = obf_level, y = accuracy * 100, color = agent, group = agent)) +\n'
'  geom_line(aes(linewidth = ifelse(agent == "Human (all)", 1.8, 0.6))) +\n'
'  geom_point(aes(size = ifelse(agent == "Human (all)", 4, 2))) +\n'
'  scale_linewidth_identity() + scale_size_identity() +\n'
'  facet_wrap(~language, ncol = 2) +\n'
'  labs(title = "Accuracy by Language & Obfuscation Level",\n'
'       x = "Obfuscation Level", y = "Accuracy (%)", color = "Agent") +\n'
'  theme(legend.position = "right")'
))

# Heatmap
cells.append(code(
'options(repr.plot.width = 16, repr.plot.height = 12)\n'
'\n'
'model_names <- sort(unique(model_baseline_acc$display_name))\n'
'\n'
'model_cols <- model_names[model_names %in% names(joined)]\n'
'heat_data <- joined %>%\n'
'  select(task_key, human_accuracy, any_of(model_cols)) %>%\n'
'  rename(Human = human_accuracy) %>%\n'
'  pivot_longer(-task_key, names_to = "agent", values_to = "accuracy") %>%\n'
'  mutate(\n'
'    language = str_extract(task_key, "^[^/]+"),\n'
'    obf_level = str_extract(task_key, "L[0-9a-z]+$")\n'
'  ) %>%\n'
'  arrange(language, obf_level)\n'
'\n'
'ggplot(heat_data, aes(x = agent, y = fct_rev(task_key), fill = accuracy)) +\n'
'  geom_tile(color = "white", linewidth = 0.3) +\n'
'  scale_fill_gradient2(low = "#d73027", mid = "#ffffbf", high = "#1a9850",\n'
'                       midpoint = 0.5, limits = c(0, 1),\n'
'                       labels = scales::percent) +\n'
'  labs(title = "Task-Level Accuracy Heatmap: Human vs Models",\n'
'       x = NULL, y = NULL, fill = "Accuracy") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 9),\n'
'        axis.text.y = element_text(size = 6))\n'
'\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.2: CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.2: Correlation Analysis\n"
"\n"
"Do humans and models find the same tasks hard? Per-task accuracy correlation across 98 shared tasks."
))

# Correlation matrix + corrplot
cells.append(code(
'model_names <- sort(unique(model_baseline_acc$display_name))\n'
'model_cols <- model_names[model_names %in% names(joined)]\n'
'\n'
'if (length(model_cols) == 0) {\n'
'  message("No model columns in joined table - check data loading")\n'
'} else {\n'
'  cor_matrix_data <- joined %>%\n'
'    select(human_accuracy, any_of(model_cols)) %>%\n'
'    rename(Human = human_accuracy)\n'
'\n'
'  # Drop columns with zero variance (constant values -> cor undefined, triggers warning)\n'
'  sd_vec <- sapply(cor_matrix_data, sd, na.rm = TRUE)\n'
'  keep <- names(sd_vec)[sd_vec > 1e-10 & !is.na(sd_vec)]\n'
'  dropped <- setdiff(names(cor_matrix_data), keep)\n'
'  if (length(dropped) > 0) {\n'
'    message("Excluded (zero variance): ", paste(dropped, collapse = ", "))\n'
'  }\n'
'  cor_matrix_data <- cor_matrix_data %>% select(all_of(keep))\n'
'\n'
'  if (length(keep) < 2) {\n'
'    message("Need at least 2 varying columns for correlation. Skipping corrplot.")\n'
'  } else {\n'
'    cor_mat <- suppressWarnings(cor(cor_matrix_data, method = "spearman", use = "pairwise.complete.obs"))\n'
'\n'
'    options(repr.plot.width = 10, repr.plot.height = 10)\n'
'    corrplot(cor_mat, method = "color", type = "lower", addCoef.col = "black",\n'
'             tl.col = "black", tl.srt = 45, number.cex = 0.8,\n'
'             title = paste0("Spearman: Per-Task Accuracy (Human + ", length(keep) - 1, " Models)"),\n'
'           mar = c(0, 0, 2, 0))\n'
'  }\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}'
))

# Scatter plots: human vs each model
cells.append(code(
'scatter_data <- model_baseline_acc %>%\n'
'  inner_join(human_task_acc, by = "task_key") %>%\n'
'  mutate(obf_level = factor(obf_level, levels = OBF_LEVELS))\n'
'\n'
'options(repr.plot.width = 16, repr.plot.height = 10)\n'
'ggplot(scatter_data, aes(x = human_accuracy, y = model_accuracy)) +\n'
'  geom_point(aes(color = obf_level, shape = language), alpha = 0.7, size = 2.5) +\n'
'  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +\n'
'  geom_smooth(method = "lm", se = TRUE, color = "black", linewidth = 0.5) +\n'
'  facet_wrap(~display_name, ncol = 4) +\n'
'  scale_color_brewer(palette = "RdYlGn", direction = -1) +\n'
'  labs(title = "Per-Task Accuracy: Human vs Each Model",\n'
'       subtitle = "Points above diagonal = model outperforms human; below = human outperforms model",\n'
'       x = "Human Accuracy", y = "Model Accuracy (BASELINE)",\n'
'       color = "Obf Level", shape = "Language") +\n'
'  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +\n'
'  theme(legend.position = "bottom")\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# Rank correlation table
cells.append(code(
'human_ranks <- human_task_acc %>%\n'
'  mutate(human_rank = rank(-human_accuracy, ties.method = "average"))\n'
'\n'
'rank_cors <- model_baseline_acc %>%\n'
'  group_by(display_name, model_type, size_B) %>%\n'
'  summarise(\n'
'    data = list(tibble(task_key, model_accuracy)),\n'
'    .groups = "drop"\n'
'  ) %>%\n'
'  mutate(\n'
'    cor_result = map(data, function(d) {\n'
'      merged <- inner_join(d, human_ranks, by = "task_key")\n'
'      if (nrow(merged) < 5) return(tibble(rho = NA, p_value = NA, n_tasks = 0))\n'
'      test <- cor.test(merged$human_accuracy, merged$model_accuracy, method = "spearman")\n'
'      tibble(rho = test$estimate, p_value = test$p.value, n_tasks = nrow(merged))\n'
'    })\n'
'  ) %>%\n'
'  select(-data) %>%\n'
'  unnest(cor_result) %>%\n'
'  arrange(desc(rho))\n'
'\n'
'cat("=== Per-Model Spearman Correlation with Human Accuracy ===\\n")\n'
'rank_cors %>%\n'
'  mutate(rho = round(rho, 3), p_value = formatC(p_value, format = "e", digits = 2)) %>%\n'
'  print(n = 20)'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.3: DIFFERENTIAL DIFFICULTY
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.3: Differential Difficulty Analysis\n"
"\n"
"Where do humans and models diverge? Identifying tasks with the largest accuracy gaps,\n"
"language-specific asymmetries, and obfuscation robustness differences."
))

# Biggest human-model gaps
cells.append(code(
'gap_data <- model_baseline_acc %>%\n'
'  inner_join(human_task_acc, by = "task_key") %>%\n'
'  mutate(gap = human_accuracy - model_accuracy)\n'
'\n'
'avg_gap <- gap_data %>%\n'
'  group_by(task_key, language, obf_level) %>%\n'
'  summarise(human_acc = first(human_accuracy),\n'
'            mean_model_acc = mean(model_accuracy, na.rm = TRUE),\n'
'            gap = human_acc - mean_model_acc, .groups = "drop")\n'
'\n'
'cat("=== Top 10 Tasks Where HUMANS Beat Models (avg across all models) ===\\n")\n'
'avg_gap %>% arrange(desc(gap)) %>% head(10) %>% print()\n'
'\n'
'cat("\\n=== Top 10 Tasks Where MODELS Beat Humans ===\\n")\n'
'avg_gap %>% arrange(gap) %>% head(10) %>% print()\n'
'\n'
'ggplot(avg_gap, aes(x = mean_model_acc, y = human_acc, color = obf_level)) +\n'
'  geom_point(aes(shape = language), size = 3, alpha = 0.8) +\n'
'  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +\n'
'  scale_color_brewer(palette = "RdYlGn", direction = -1) +\n'
'  labs(title = "Task Difficulty: Human vs Average Model Accuracy",\n'
'       subtitle = "Above diagonal = humans better; below = models better",\n'
'       x = "Mean Model Accuracy (BASELINE)", y = "Human Accuracy") +\n'
'  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +\n'
'  theme(legend.position = "right")'
))

# Obfuscation sensitivity + language gap
cells.append(code(
'obf_sensitivity <- function(acc_df, id_col, val_col) {\n'
'  acc_df %>%\n'
'    filter(obf_level %in% c("L0", "L3")) %>%\n'
'    select(!!sym(id_col), obf_level, !!sym(val_col)) %>%\n'
'    pivot_wider(names_from = obf_level, values_from = !!sym(val_col)) %>%\n'
'    mutate(drop = L0 - L3)\n'
'}\n'
'\n'
'# Human sensitivity by language\n'
'human_sens <- human_df %>%\n'
'  group_by(language, obf_level = as.character(obf_level)) %>%\n'
'  summarise(acc = mean(is_correct), .groups = "drop") %>%\n'
'  obf_sensitivity("language", "acc") %>%\n'
'  mutate(agent = "Human", agent_type = "Human")\n'
'\n'
'# Model sensitivity by language (direct pivot; group_modify chunk lacks language column)\n'
'model_sens <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  mutate(language = str_to_title(language), obf_level = obfuscation_level) %>%\n'
'  filter(obf_level %in% c("L0", "L3")) %>%\n'
'  group_by(display_name, model_type, language, obf_level) %>%\n'
'  summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'  pivot_wider(names_from = obf_level, values_from = acc) %>%\n'
'  mutate(drop = L0 - L3, agent = display_name, agent_type = model_type) %>%\n'
'  select(agent, agent_type, language, drop)\n'
'\n'
'sens_combined <- bind_rows(human_sens, model_sens) %>%\n'
'  mutate(agent = fct_reorder(agent, drop, .fun = mean))\n'
'\n'
'ggplot(sens_combined, aes(x = agent, y = drop * 100, fill = language)) +\n'
'  geom_col(position = "dodge", width = 0.7) +\n'
'  geom_hline(yintercept = 0, linetype = "dashed") +\n'
'  coord_flip() +\n'
'  labs(title = "Obfuscation Sensitivity: L0 -> L3 Accuracy Drop",\n'
'       subtitle = "Larger drop = more vulnerable to obfuscation",\n'
'       x = NULL, y = "Accuracy Drop (pp)", fill = "Language") +\n'
'  theme(legend.position = "bottom")'
))

# Per-snippet vulnerability scatter
cells.append(code(
'human_snippet_sens <- human_df %>%\n'
'  group_by(language, snippet_id, obf_level = as.character(obf_level)) %>%\n'
'  summarise(acc = mean(is_correct), .groups = "drop") %>%\n'
'  filter(obf_level %in% c("L0", "L3")) %>%\n'
'  pivot_wider(names_from = obf_level, values_from = acc) %>%\n'
'  mutate(human_drop = L0 - L3) %>%\n'
'  select(language, snippet_id, human_drop)\n'
'\n'
'model_snippet_sens <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  mutate(language = str_to_title(language), obf_level = obfuscation_level) %>%\n'
'  filter(obf_level %in% c("L0", "L3")) %>%\n'
'  group_by(display_name, language, snippet_id = as.character(question_number), obf_level) %>%\n'
'  summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'  pivot_wider(names_from = obf_level, values_from = acc) %>%\n'
'  mutate(model_drop = L0 - L3) %>%\n'
'  select(display_name, language, snippet_id, model_drop)\n'
'\n'
'vuln_scatter <- model_snippet_sens %>%\n'
'  inner_join(human_snippet_sens, by = c("language", "snippet_id"))\n'
'\n'
'ggplot(vuln_scatter, aes(x = human_drop * 100, y = model_drop * 100)) +\n'
'  geom_point(aes(color = language), alpha = 0.6, size = 2) +\n'
'  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +\n'
'  geom_smooth(method = "lm", se = TRUE, color = "black", linewidth = 0.5) +\n'
'  facet_wrap(~display_name, ncol = 4) +\n'
'  labs(title = "Per-Snippet Obfuscation Vulnerability: Human vs Model",\n'
'       subtitle = "Each point = one snippet. Above diagonal = model more vulnerable than humans",\n'
'       x = "Human L0->L3 Drop (pp)", y = "Model L0->L3 Drop (pp)") +\n'
'  theme(legend.position = "bottom")'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.4: COMPLEXITY-PERFORMANCE TRIANGLE
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.4: Complexity-Performance Triangle\n"
"\n"
"Does code complexity predict human and model accuracy equally? Comparing how\n"
"complexity metrics correlate with performance for each agent type."
))

# Complexity correlation comparison
cells.append(code(
'complexity_cols <- c("code_chars", "line_count", "cyclomatic_complexity",\n'
'                     "halstead_volume", "halstead_difficulty", "halstead_effort",\n'
'                     "maintainability_index", "max_nesting_depth",\n'
'                     "avg_identifier_len", "cognitive_complexity")\n'
'\n'
'model_names <- sort(unique(model_baseline_acc$display_name))\n'
'\n'
'# Compute Spearman correlation of each complexity metric with each agent\'s accuracy\n'
'cor_results <- list()\n'
'for (metric in complexity_cols) {\n'
'  human_cor <- cor(joined[[metric]], joined$human_accuracy,\n'
'                   method = "spearman", use = "pairwise.complete.obs")\n'
'  row <- tibble(metric = metric, agent = "Human", rho = human_cor, agent_type = "Human")\n'
'  cor_results <- c(cor_results, list(row))\n'
'  for (mn in model_names) {\n'
'    if (mn %in% names(joined)) {\n'
'      m_cor <- cor(joined[[metric]], joined[[mn]],\n'
'                   method = "spearman", use = "pairwise.complete.obs")\n'
'      mtype <- MODEL_META %>% filter(display_name == mn) %>% pull(model_type)\n'
'      row <- tibble(metric = metric, agent = mn, rho = m_cor, agent_type = mtype)\n'
'      cor_results <- c(cor_results, list(row))\n'
'    }\n'
'  }\n'
'}\n'
'complexity_cors <- bind_rows(cor_results)\n'
'\n'
'ggplot(complexity_cors, aes(x = metric, y = rho, fill = agent_type)) +\n'
'  geom_boxplot(alpha = 0.7, outlier.size = 1) +\n'
'  geom_hline(yintercept = 0, linetype = "dashed") +\n'
'  coord_flip() +\n'
'  scale_fill_manual(values = c(TYPE_COLORS, "Human" = "#222222")) +\n'
'  labs(title = "Complexity-Accuracy Correlation by Agent Type",\n'
'       subtitle = "Spearman rho: how strongly each complexity metric predicts accuracy",\n'
'       x = "Complexity Metric", y = "Spearman rho", fill = "Type") +\n'
'  theme(legend.position = "bottom")'
))

# Paired complexity correlation: human vs each model
cells.append(code(
'human_cors <- complexity_cors %>% filter(agent == "Human") %>%\n'
'  select(metric, human_rho = rho)\n'
'\n'
'paired_cors <- complexity_cors %>%\n'
'  filter(agent != "Human") %>%\n'
'  left_join(human_cors, by = "metric")\n'
'\n'
'ggplot(paired_cors, aes(x = human_rho, y = rho, color = agent_type)) +\n'
'  geom_point(size = 2.5, alpha = 0.7) +\n'
'  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +\n'
'  geom_text(aes(label = metric), size = 2, nudge_y = 0.02, check_overlap = TRUE) +\n'
'  facet_wrap(~agent, ncol = 4) +\n'
'  scale_color_manual(values = TYPE_COLORS) +\n'
'  labs(title = "Complexity Sensitivity: Human vs Each Model",\n'
'       subtitle = "On diagonal = same sensitivity; above = model more affected by complexity",\n'
'       x = "Human: Complexity-Accuracy rho", y = "Model: Complexity-Accuracy rho") +\n'
'  coord_equal() +\n'
'  theme(legend.position = "bottom")'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.5: PROMPT CONDITION EFFECTS
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.5: Prompt Condition Effects vs Human Baseline\n"
"\n"
"How do different prompting strategies change model accuracy relative to human accuracy?"
))

cells.append(code(
'key_conditions <- c("BASELINE", "S1", "S2", "S2+", "S2_ONESHOT",\n'
'                    "WM_TAX_ONESHOT", "TOKEN_UNLIMITED")\n'
'\n'
'model_cond_acc <- model_df %>%\n'
'  filter(condition %in% key_conditions) %>%\n'
'  mutate(language = str_to_title(language)) %>%\n'
'  group_by(display_name, model_type, condition) %>%\n'
'  summarise(accuracy = mean(correct, na.rm = TRUE), .groups = "drop")\n'
'\n'
'human_ref <- mean(human_df$is_correct)\n'
'\n'
'ggplot(model_cond_acc, aes(x = condition, y = accuracy * 100, fill = model_type)) +\n'
'  geom_col(position = "dodge", width = 0.7) +\n'
'  geom_hline(yintercept = human_ref * 100, linetype = "dashed", color = "black", linewidth = 1) +\n'
'  annotate("text", x = 0.5, y = human_ref * 100 + 2,\n'
'           label = paste0("Human: ", round(human_ref * 100, 1), "%"),\n'
'           hjust = 0, fontface = "bold", size = 3.5) +\n'
'  facet_wrap(~display_name, ncol = 4, scales = "free_y") +\n'
'  scale_fill_manual(values = TYPE_COLORS) +\n'
'  labs(title = "Model Accuracy by Prompt Condition vs Human Baseline",\n'
'       x = "Condition", y = "Accuracy (%)", fill = "Model Type") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7),\n'
'        legend.position = "bottom")'
))

# Best-case model vs human
cells.append(code(
'best_model <- model_df %>%\n'
'  filter(condition %in% key_conditions) %>%\n'
'  group_by(task_key, display_name, model_type) %>%\n'
'  summarise(best_accuracy = max(mean(correct, na.rm = TRUE)), .groups = "drop") %>%\n'
'  inner_join(human_task_acc, by = "task_key")\n'
'\n'
'best_overall <- best_model %>%\n'
'  group_by(display_name, model_type) %>%\n'
'  summarise(best_acc = mean(best_accuracy, na.rm = TRUE), .groups = "drop") %>%\n'
'  mutate(agent = display_name, agent_type = model_type)\n'
'\n'
'best_chart <- bind_rows(\n'
'  tibble(agent = "Human (all)", best_acc = human_ref, agent_type = "Human"),\n'
'  best_overall %>% select(agent, best_acc, agent_type)\n'
') %>% mutate(agent = fct_reorder(agent, best_acc))\n'
'\n'
'ggplot(best_chart, aes(x = agent, y = best_acc * 100, fill = agent_type)) +\n'
'  geom_col(width = 0.7) +\n'
'  geom_text(aes(label = sprintf("%.1f%%", best_acc * 100)), hjust = -0.1, size = 3.5) +\n'
'  coord_flip(ylim = c(0, 100)) +\n'
'  scale_fill_manual(values = c(TYPE_COLORS, "Human" = "#222222")) +\n'
'  labs(title = "Best-Case Model Accuracy (across key conditions) vs Human",\n'
'       x = NULL, y = "Accuracy (%)", fill = "Type") +\n'
'  theme(legend.position = "bottom")'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.6: EXPERIENCE-MODEL ALIGNMENT
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.6: Experience Level vs Model Type Alignment\n"
"\n"
"Which models behave most like beginner, intermediate, or expert humans?\n"
"\n"
"- Human experience: 1=Beginner, 2=Intermediate, 3=Expert (language-specific self-report)\n"
"- Model types: Reasoning, Coder, Instruct | Sizes: Small (<1B), Medium (3-4B), Large (6-8B)"
))

# Experience-model alignment matrix
cells.append(code(
'# Compute per-task accuracy for each experience group\n'
'human_exp_wide <- human_exp_acc %>%\n'
'  select(task_key, exp_label, accuracy) %>%\n'
'  pivot_wider(names_from = exp_label, values_from = accuracy, names_prefix = "Human_")\n'
'\n'
'# Merge with model wide data (no drop_na -- pairwise handling below)\n'
'alignment_data <- human_exp_wide %>%\n'
'  inner_join(model_wide, by = "task_key")\n'
'\n'
'# Compute correlation of each model with each experience group\n'
'exp_levels <- c("Human_Beginner", "Human_Intermediate", "Human_Expert")\n'
'model_cols <- intersect(names(alignment_data), sort(unique(model_baseline_acc$display_name)))\n'
'\n'
'align_cors <- expand_grid(exp_group = exp_levels, model_col = model_cols) %>%\n'
'  rowwise() %>%\n'
'  mutate(\n'
'    rho = {\n'
'      x <- alignment_data[[exp_group]]\n'
'      y <- alignment_data[[model_col]]\n'
'      ok <- complete.cases(x, y)\n'
'      if (sum(ok) < 5 || sd(x[ok]) < 1e-12 || sd(y[ok]) < 1e-12) NA_real_\n'
'      else suppressWarnings(cor(x[ok], y[ok], method = "spearman"))\n'
'    }\n'
'  ) %>%\n'
'  ungroup() %>%\n'
'  mutate(\n'
'    exp_group = str_remove(exp_group, "Human_"),\n'
'    exp_group = factor(exp_group, levels = c("Beginner", "Intermediate", "Expert")),\n'
'    model_type = MODEL_META$model_type[match(model_col, MODEL_META$display_name)],\n'
'    size_B = MODEL_META$size_B[match(model_col, MODEL_META$display_name)]\n'
'  )\n'
'\n'
'options(repr.plot.width = 12, repr.plot.height = 7)\n'
'ggplot(align_cors, aes(x = model_col, y = exp_group, fill = rho)) +\n'
'  geom_tile(color = "white", linewidth = 0.5) +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 4) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = median(align_cors$rho, na.rm = TRUE), na.value = "grey90") +\n'
'  labs(title = "Experience-Model Alignment Matrix",\n'
'       subtitle = "Spearman correlation of per-task accuracy (human experience group vs model)",\n'
'       x = "Model", y = "Human Experience Level", fill = "rho") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# Accuracy profile overlay
cells.append(code(
'human_exp_level <- human_df %>%\n'
'  group_by(exp_label, obf_level) %>%\n'
'  summarise(accuracy = mean(is_correct), .groups = "drop") %>%\n'
'  mutate(agent = paste0("Human: ", exp_label),\n'
'         agent_group = "Human",\n'
'         line_type = "Human")\n'
'\n'
'model_type_level <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  mutate(obf_level = factor(obfuscation_level, levels = OBF_LEVELS)) %>%\n'
'  group_by(model_type, obf_level) %>%\n'
'  summarise(accuracy = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'  mutate(agent = paste0("Model: ", model_type),\n'
'         agent_group = "Model",\n'
'         line_type = "Model")\n'
'\n'
'overlay_data <- bind_rows(human_exp_level, model_type_level)\n'
'\n'
'ggplot(overlay_data, aes(x = obf_level, y = accuracy * 100,\n'
'                         color = agent, group = agent, linetype = line_type)) +\n'
'  geom_line(linewidth = 1.2) +\n'
'  geom_point(size = 3) +\n'
'  scale_linetype_manual(values = c("Human" = "solid", "Model" = "dashed")) +\n'
'  labs(title = "Accuracy Profiles: Human Experience Levels vs Model Types",\n'
'       subtitle = "Solid = human groups; dashed = model type averages",\n'
'       x = "Obfuscation Level", y = "Accuracy (%)",\n'
'       color = "Agent", linetype = "Source") +\n'
'  theme(legend.position = "right")'
))

# Size-experience ladder
cells.append(code(
'# For each model, find which experience group it correlates with most\n'
'best_match <- align_cors %>%\n'
'  group_by(model_col) %>%\n'
'  slice_max(rho, n = 1) %>%\n'
'  ungroup() %>%\n'
'  rename(best_exp = exp_group, best_rho = rho)\n'
'\n'
'ggplot(best_match, aes(x = size_B, y = best_rho,\n'
'                       color = model_type, shape = best_exp)) +\n'
'  geom_point(size = 5) +\n'
'  geom_text(aes(label = model_col), nudge_y = 0.015, size = 3, check_overlap = TRUE) +\n'
'  scale_color_manual(values = TYPE_COLORS) +\n'
'  labs(title = "Size-Experience Ladder: Model Size vs Best Human Experience Match",\n'
'       subtitle = "Do larger models align better with more experienced humans?",\n'
'       x = "Model Size (Billion Parameters)", y = "Spearman rho (best experience match)",\n'
'       color = "Model Type", shape = "Best Matching\\nExperience") +\n'
'  theme(legend.position = "right")'
))

# Language-specific alignment
cells.append(code(
'# Per-task accuracy by experience and language\n'
'human_exp_lang <- human_df %>%\n'
'  group_by(task_key, language, exp_label) %>%\n'
'  summarise(accuracy = mean(is_correct), .groups = "drop")\n'
'\n'
'lang_align <- list()\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  for (exp_lev in c("Beginner", "Intermediate", "Expert")) {\n'
'    h_acc <- human_exp_lang %>%\n'
'      filter(language == lang, exp_label == exp_lev) %>%\n'
'      select(task_key, human_acc = accuracy)\n'
'    for (mn in model_cols) {\n'
'      m_acc <- model_baseline_acc %>%\n'
'        filter(display_name == mn) %>%\n'
'        select(task_key, model_acc = model_accuracy)\n'
'      merged <- inner_join(h_acc, m_acc, by = "task_key")\n'
'      if (nrow(merged) >= 5) {\n'
'        r <- cor(merged$human_acc, merged$model_acc, method = "spearman", use = "complete.obs")\n'
'        lang_align <- c(lang_align, list(tibble(\n'
'          language = lang, exp_group = exp_lev, model = mn, rho = r\n'
'        )))\n'
'      }\n'
'    }\n'
'  }\n'
'}\n'
'lang_align_df <- bind_rows(lang_align) %>%\n'
'  mutate(\n'
'    exp_group = factor(exp_group, levels = c("Beginner", "Intermediate", "Expert")),\n'
'    model_type = MODEL_META$model_type[match(model, MODEL_META$display_name)]\n'
'  )\n'
'\n'
'ggplot(lang_align_df, aes(x = model, y = rho, fill = exp_group)) +\n'
'  geom_col(position = "dodge", width = 0.7) +\n'
'  facet_wrap(~language, ncol = 1) +\n'
'  scale_fill_manual(values = EXP_COLORS) +\n'
'  coord_flip() +\n'
'  labs(title = "Language-Specific Experience-Model Alignment",\n'
'       subtitle = "Spearman rho: per-task accuracy correlation, split by language",\n'
'       x = NULL, y = "Spearman rho", fill = "Human Experience") +\n'
'  theme(legend.position = "bottom")'
))

# Radar-style profile
cells.append(code(
'# Build profile data for radar-style comparison\n'
'# Axes: JS_acc, Python_acc, L0_acc, L3_acc, obf_robustness (1 - drop)\n'
'build_profile <- function(acc_df, lang_col, obf_col, correct_col, agent_name) {\n'
'  js  <- mean(acc_df[[correct_col]][acc_df[[lang_col]] == "JavaScript"], na.rm = TRUE)\n'
'  py  <- mean(acc_df[[correct_col]][acc_df[[lang_col]] == "Python"], na.rm = TRUE)\n'
'  l0  <- mean(acc_df[[correct_col]][acc_df[[obf_col]] == "L0"], na.rm = TRUE)\n'
'  l3  <- mean(acc_df[[correct_col]][acc_df[[obf_col]] == "L3"], na.rm = TRUE)\n'
'  rob <- 1 - max(0, l0 - l3)\n'
'  tibble(agent = agent_name,\n'
'         axis = c("JS Accuracy", "Python Accuracy", "L0 Accuracy", "L3 Accuracy", "Obf Robustness"),\n'
'         value = c(js, py, l0, l3, rob))\n'
'}\n'
'\n'
'# Human profiles by experience\n'
'profiles <- list()\n'
'for (exp_lev in c("Beginner", "Intermediate", "Expert")) {\n'
'  sub <- human_df %>% filter(exp_label == exp_lev)\n'
'  profiles <- c(profiles, list(build_profile(sub, "language", "obf_level", "is_correct",\n'
'                                             paste0("Human: ", exp_lev))))\n'
'}\n'
'\n'
'# Model profiles by type\n'
'for (mt in c("Reasoning", "Coder", "Instruct")) {\n'
'  sub <- model_df %>%\n'
'    filter(condition == "BASELINE", model_type == mt) %>%\n'
'    mutate(language = str_to_title(language), obf_level = obfuscation_level)\n'
'  profiles <- c(profiles, list(build_profile(sub, "language", "obf_level", "correct",\n'
'                                             paste0("Model: ", mt))))\n'
'}\n'
'\n'
'profile_df <- bind_rows(profiles) %>%\n'
'  mutate(axis = factor(axis, levels = c("JS Accuracy", "Python Accuracy",\n'
'                                         "L0 Accuracy", "L3 Accuracy", "Obf Robustness")))\n'
'\n'
'# Polar bar chart (radar approximation in ggplot2)\n'
'ggplot(profile_df, aes(x = axis, y = value, fill = agent, group = agent)) +\n'
'  geom_col(position = "dodge", width = 0.7, alpha = 0.8) +\n'
'  coord_polar() +\n'
'  scale_fill_brewer(palette = "Set2") +\n'
'  labs(title = "Performance Profiles: Human Experience Groups vs Model Types",\n'
'       y = "Score", x = NULL, fill = "Agent") +\n'
'  theme(legend.position = "right",\n'
'        axis.text.x = element_text(size = 9))'
))

# ═══════════════════════════════════════════════════════════════════════════
# L.7: GRAND SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════
cells.append(md(
"## L.7: Grand Summary Statistics Table\n"
"\n"
"One unified table comparing all agents across key performance dimensions."
))

cells.append(code(
'# Human summaries\n'
'human_summary <- human_df %>%\n'
'  group_by(exp_label) %>%\n'
'  summarise(\n'
'    overall = mean(is_correct),\n'
'    js_acc  = mean(is_correct[language == "JavaScript"]),\n'
'    py_acc  = mean(is_correct[language == "Python"]),\n'
'    l0_acc  = mean(is_correct[obf_level == "L0"]),\n'
'    l3_acc  = mean(is_correct[obf_level == "L3"]),\n'
'    .groups = "drop"\n'
'  ) %>%\n'
'  mutate(l0_l3_drop = l0_acc - l3_acc,\n'
'         agent = paste0("Human (", exp_label, ")"),\n'
'         agent_type = "Human", size_B = NA, cor_with_human = NA) %>%\n'
'  select(agent, agent_type, size_B, overall, js_acc, py_acc, l0_acc, l3_acc, l0_l3_drop, cor_with_human)\n'
'\n'
'human_all <- tibble(\n'
'  agent = "Human (All)", agent_type = "Human", size_B = NA,\n'
'  overall = mean(human_df$is_correct),\n'
'  js_acc  = mean(human_df$is_correct[human_df$language == "JavaScript"]),\n'
'  py_acc  = mean(human_df$is_correct[human_df$language == "Python"]),\n'
'  l0_acc  = mean(human_df$is_correct[human_df$obf_level == "L0"]),\n'
'  l3_acc  = mean(human_df$is_correct[human_df$obf_level == "L3"]),\n'
'  l0_l3_drop = l0_acc - l3_acc, cor_with_human = 1.0\n'
')\n'
'\n'
'# Model summaries\n'
'model_summary <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  mutate(language = str_to_title(language)) %>%\n'
'  group_by(display_name, model_type, size_B) %>%\n'
'  summarise(\n'
'    overall = mean(correct, na.rm = TRUE),\n'
'    js_acc  = mean(correct[language == "Javascript"], na.rm = TRUE),\n'
'    py_acc  = mean(correct[language == "Python"], na.rm = TRUE),\n'
'    l0_acc  = mean(correct[obfuscation_level == "L0"], na.rm = TRUE),\n'
'    l3_acc  = mean(correct[obfuscation_level == "L3"], na.rm = TRUE),\n'
'    .groups = "drop"\n'
'  ) %>%\n'
'  mutate(l0_l3_drop = l0_acc - l3_acc) %>%\n'
'  rename(agent = display_name, agent_type = model_type)\n'
'\n'
'# Add correlation with human\n'
'model_summary <- model_summary %>%\n'
'  left_join(rank_cors %>% select(display_name, rho) %>% rename(agent = display_name, cor_with_human = rho),\n'
'            by = "agent")\n'
'\n'
'# Also find best-matching experience level per model\n'
'best_exp_match <- align_cors %>%\n'
'  group_by(model_col) %>%\n'
'  slice_max(rho, n = 1) %>%\n'
'  ungroup() %>%\n'
'  select(model_col, best_exp_match = exp_group)\n'
'\n'
'model_summary <- model_summary %>%\n'
'  left_join(best_exp_match, by = c("agent" = "model_col"))\n'
'\n'
'# Combine\n'
'grand_summary <- bind_rows(human_all, human_summary, model_summary) %>%\n'
'  mutate(across(c(overall, js_acc, py_acc, l0_acc, l3_acc, l0_l3_drop, cor_with_human),\n'
'                ~round(. * 100, 1))) %>%\n'
'  select(agent, agent_type, size_B, overall, js_acc, py_acc, l0_acc, l3_acc,\n'
'         l0_l3_drop, cor_with_human, everything())\n'
'\n'
'cat("\\n========== GRAND SUMMARY ==========\\n\\n")\n'
'print(grand_summary, n = 20, width = Inf)\n'
'\n'
'# Save to CSV\n'
'write_csv(grand_summary, file.path(RESULTS_DIR, "human_vs_model_summary.csv"))\n'
'cat("\\nSaved to:", file.path(RESULTS_DIR, "human_vs_model_summary.csv"), "\\n")'
))

# ═══════════════════════════════════════════════════════════════════════════
# PART M: COMPREHENSIVE SPEARMAN CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

cells.append(md(
"---\n"
"# Part M: Comprehensive Spearman Correlation Analysis\n"
"\n"
"Systematically computing rank correlations across every meaningful pairing of:\n"
"human experience groups, model types/sizes, obfuscation levels, languages,\n"
"code complexity metrics, response time, and model reasoning effort."
))

# M.1: Safe wrapper + timing data
cells.append(md("## M.1: Setup -- safe_spearman() and timing data"))

cells.append(code(
'safe_spearman <- function(x, y, min_n = 5) {\n'
'  ok <- complete.cases(x, y)\n'
'  x2 <- x[ok]; y2 <- y[ok]\n'
'  if (length(x2) < min_n || sd(x2) < 1e-12 || sd(y2) < 1e-12)\n'
'    return(tibble(rho = NA_real_, p_value = NA_real_, n = length(x2)))\n'
'  tt <- suppressWarnings(cor.test(x2, y2, method = "spearman"))\n'
'  tibble(rho = unname(tt$estimate), p_value = tt$p.value, n = length(x2))\n'
'}\n'
'\n'
'# Load timing data\n'
'load(file.path(R_DIR, "jan11_verify_with_time.RData"))\n'
'time_df <- verify_with_time %>%\n'
'  mutate(\n'
'    language   = str_extract(question_tag, "^[^/]+"),\n'
'    snippet_id = str_extract(question_tag, "(?<=/)[0-9]+"),\n'
'    obf_level  = factor(str_extract(question_tag, "L[0-9a-z]+$"), levels = OBF_LEVELS),\n'
'    task_key   = question_tag\n'
'  )\n'
'\n'
'# Per-task mean response time\n'
'human_time <- time_df %>%\n'
'  group_by(task_key) %>%\n'
'  summarise(mean_time = mean(question_time, na.rm = TRUE), .groups = "drop")\n'
'\n'
'# Model per-task mean CoT and generation time (BASELINE)\n'
'model_effort <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(task_key, display_name) %>%\n'
'  summarise(mean_cot = mean(cot_token_count, na.rm = TRUE),\n'
'            mean_gen_time = mean(generation_time_ms, na.rm = TRUE), .groups = "drop")\n'
'\n'
'cat("Timing data loaded:", nrow(time_df), "rows\\n")\n'
'cat("Human per-task times:", nrow(human_time), "tasks\\n")\n'
'cat("Model effort rows:", nrow(model_effort), "\\n")\n'
'\n'
'# Master correlation catalog\n'
'all_cors <- list()'
))

# M.2: Human Experience Cross-Correlations
cells.append(md(
"## M.2: Human Experience Cross-Correlations\n"
"\n"
"Do beginners, intermediates, and experts agree on which tasks are hard?"
))

cells.append(code(
'# Build wide table of human accuracy by experience group\n'
'exp_wide <- human_exp_acc %>%\n'
'  select(task_key, language, obf_level, exp_label, accuracy) %>%\n'
'  pivot_wider(names_from = exp_label, values_from = accuracy)\n'
'\n'
'exp_pairs <- list(c("Beginner", "Intermediate"), c("Beginner", "Expert"),\n'
'                  c("Intermediate", "Expert"))\n'
'\n'
'# Overall\n'
'for (p in exp_pairs) {\n'
'  r <- safe_spearman(exp_wide[[p[1]]], exp_wide[[p[2]]])\n'
'  all_cors <<- c(all_cors, list(r %>% mutate(var_x = p[1], var_y = p[2],\n'
'                                             category = "HumanExp_Overall")))\n'
'}\n'
'\n'
'# By language\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  sub <- exp_wide %>% filter(language == lang)\n'
'  for (p in exp_pairs) {\n'
'    r <- safe_spearman(sub[[p[1]]], sub[[p[2]]])\n'
'    all_cors <<- c(all_cors, list(r %>% mutate(var_x = p[1], var_y = p[2],\n'
'                                               category = paste0("HumanExp_", lang))))\n'
'  }\n'
'}\n'
'\n'
'# By obfuscation level\n'
'for (lev in OBF_LEVELS) {\n'
'  sub <- exp_wide %>% filter(obf_level == lev)\n'
'  for (p in exp_pairs) {\n'
'    r <- safe_spearman(sub[[p[1]]], sub[[p[2]]])\n'
'    all_cors <<- c(all_cors, list(r %>% mutate(var_x = p[1], var_y = p[2],\n'
'                                               category = paste0("HumanExp_", lev))))\n'
'  }\n'
'}\n'
'\n'
'exp_cors <- bind_rows(all_cors) %>% filter(str_starts(category, "HumanExp"))\n'
'cat("Experience cross-correlations:", nrow(exp_cors), "\\n")\n'
'\n'
'ggplot(exp_cors, aes(x = paste(var_x, "vs", var_y), y = rho, fill = category)) +\n'
'  geom_col(position = "dodge", width = 0.7) +\n'
'  geom_hline(yintercept = 0, linetype = "dashed") +\n'
'  coord_flip() +\n'
'  labs(title = "Human Experience Cross-Correlations (Spearman)",\n'
'       subtitle = "Per-task accuracy agreement between experience groups",\n'
'       x = NULL, y = "Spearman rho", fill = "Subset") +\n'
'  theme(legend.position = "right")'
))

# M.3: Model Cross-Correlations
cells.append(md(
"## M.3: Model Cross-Correlations\n"
"\n"
"8x8 pairwise model agreement on task difficulty, grouped by type."
))

cells.append(code(
'model_names <- sort(unique(model_baseline_acc$display_name))\n'
'model_task_wide <- model_baseline_acc %>%\n'
'  select(task_key, display_name, model_accuracy) %>%\n'
'  pivot_wider(names_from = display_name, values_from = model_accuracy, values_fn = mean)\n'
'\n'
'# Pairwise model correlations (overall)\n'
'model_pairs <- combn(model_names, 2, simplify = FALSE)\n'
'for (p in model_pairs) {\n'
'  if (p[1] %in% names(model_task_wide) && p[2] %in% names(model_task_wide)) {\n'
'    r <- safe_spearman(model_task_wide[[p[1]]], model_task_wide[[p[2]]])\n'
'    t1 <- MODEL_META$model_type[match(p[1], MODEL_META$display_name)]\n'
'    t2 <- MODEL_META$model_type[match(p[2], MODEL_META$display_name)]\n'
'    pair_type <- ifelse(t1 == t2, "within-type", "between-type")\n'
'    all_cors <<- c(all_cors, list(r %>% mutate(var_x = p[1], var_y = p[2],\n'
'                                               category = paste0("ModelPair_", pair_type))))\n'
'  }\n'
'}\n'
'\n'
'# By language\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  lang_sub <- model_df %>%\n'
'    filter(condition == "BASELINE", str_to_title(language) == lang) %>%\n'
'    group_by(task_key, display_name) %>%\n'
'    summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'    pivot_wider(names_from = display_name, values_from = acc, values_fn = mean)\n'
'  for (p in model_pairs) {\n'
'    if (p[1] %in% names(lang_sub) && p[2] %in% names(lang_sub)) {\n'
'      r <- safe_spearman(lang_sub[[p[1]]], lang_sub[[p[2]]])\n'
'      all_cors <<- c(all_cors, list(r %>% mutate(var_x = p[1], var_y = p[2],\n'
'                                                 category = paste0("ModelPair_", lang))))\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'# Visualize: corrplot of model-model (overall)\n'
'mc <- model_task_wide %>% select(any_of(model_names))\n'
'sd_chk <- sapply(mc, sd, na.rm = TRUE)\n'
'mc_keep <- mc %>% select(all_of(names(sd_chk)[sd_chk > 1e-12 & !is.na(sd_chk)]))\n'
'if (ncol(mc_keep) >= 2) {\n'
'  mm_cor <- cor(mc_keep, method = "spearman", use = "pairwise.complete.obs")\n'
'  options(repr.plot.width = 9, repr.plot.height = 9)\n'
'  corrplot(mm_cor, method = "color", type = "lower", addCoef.col = "black",\n'
'           tl.col = "black", tl.srt = 45, number.cex = 0.7,\n'
'           title = "Model-Model Spearman (BASELINE per-task accuracy)",\n'
'           mar = c(0, 0, 2, 0))\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}\n'
'\n'
'# Boxplot within vs between type\n'
'model_pair_cors <- bind_rows(all_cors) %>% filter(str_starts(category, "ModelPair_within|ModelPair_between"))\n'
'if (nrow(model_pair_cors) > 0) {\n'
'  ggplot(model_pair_cors, aes(x = category, y = rho, fill = category)) +\n'
'    geom_boxplot(alpha = 0.7) + geom_jitter(width = 0.15, size = 2) +\n'
'    labs(title = "Model Agreement: Within-Type vs Between-Type",\n'
'         x = NULL, y = "Spearman rho") +\n'
'    theme(legend.position = "none")\n'
'}'
))

# M.4: Experience-Model Full Matrix
cells.append(md(
"## M.4: Experience-Model Full Matrix\n"
"\n"
"Expanding the alignment matrix by language, obfuscation level, model type, and size."
))

cells.append(code(
'# By language + by level\n'
'for (lang in c(NA, "JavaScript", "Python")) {\n'
'  for (lev in c(NA, OBF_LEVELS)) {\n'
'    sub_human <- exp_wide\n'
'    if (!is.na(lang)) sub_human <- sub_human %>% filter(language == lang)\n'
'    if (!is.na(lev))  sub_human <- sub_human %>% filter(obf_level == lev)\n'
'\n'
'    sub_model_bl <- model_df %>%\n'
'      filter(condition == "BASELINE") %>%\n'
'      { if (!is.na(lang)) filter(., str_to_title(language) == lang) else . } %>%\n'
'      { if (!is.na(lev))  filter(., obfuscation_level == lev) else . } %>%\n'
'      group_by(task_key, display_name) %>%\n'
'      summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'      pivot_wider(names_from = display_name, values_from = acc, values_fn = mean)\n'
'\n'
'    merged <- sub_human %>% inner_join(sub_model_bl, by = "task_key")\n'
'    cat_label <- paste0("ExpModel",\n'
'                        ifelse(is.na(lang), "", paste0("_", lang)),\n'
'                        ifelse(is.na(lev), "", paste0("_", lev)))\n'
'\n'
'    for (exp_lev in c("Beginner", "Intermediate", "Expert")) {\n'
'      for (mn in model_names) {\n'
'        if (exp_lev %in% names(merged) && mn %in% names(merged)) {\n'
'          r <- safe_spearman(merged[[exp_lev]], merged[[mn]])\n'
'          all_cors <<- c(all_cors, list(r %>% mutate(\n'
'            var_x = exp_lev, var_y = mn, category = cat_label)))\n'
'        }\n'
'      }\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'# Also by model type and size\n'
'for (exp_lev in c("Beginner", "Intermediate", "Expert")) {\n'
'  for (grp in c("model_type", "size_cat")) {\n'
'    type_acc <- model_df %>%\n'
'      filter(condition == "BASELINE") %>%\n'
'      group_by(task_key, grp_val = !!sym(grp)) %>%\n'
'      summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop") %>%\n'
'      pivot_wider(names_from = grp_val, values_from = acc, values_fn = mean)\n'
'    merged <- exp_wide %>% inner_join(type_acc, by = "task_key")\n'
'    for (g in setdiff(names(type_acc), "task_key")) {\n'
'      if (g %in% names(merged) && exp_lev %in% names(merged)) {\n'
'        r <- safe_spearman(merged[[exp_lev]], merged[[g]])\n'
'        all_cors <<- c(all_cors, list(r %>% mutate(\n'
'          var_x = exp_lev, var_y = g, category = paste0("ExpVs_", grp))))\n'
'      }\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'exp_model_cors <- bind_rows(all_cors) %>% filter(str_starts(category, "ExpModel$"))\n'
'cat("ExpModel overall correlations:", nrow(exp_model_cors), "\\n")\n'
'\n'
'# Faceted heatmap by language\n'
'em_lang <- bind_rows(all_cors) %>%\n'
'  filter(category %in% c("ExpModel_JavaScript", "ExpModel_Python")) %>%\n'
'  mutate(language = str_remove(category, "ExpModel_"),\n'
'         var_x = factor(var_x, levels = c("Beginner", "Intermediate", "Expert")))\n'
'\n'
'if (nrow(em_lang) > 0) {\n'
'  options(repr.plot.width = 14, repr.plot.height = 7)\n'
'  ggplot(em_lang, aes(x = var_y, y = var_x, fill = rho)) +\n'
'    geom_tile(color = "white") +\n'
'    geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 3) +\n'
'    scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                         midpoint = 0, na.value = "grey90") +\n'
'    facet_wrap(~language, ncol = 1) +\n'
'    labs(title = "Experience-Model Alignment by Language",\n'
'         x = "Model", y = "Experience") +\n'
'    theme(axis.text.x = element_text(angle = 45, hjust = 1))\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}'
))

# M.5: Obfuscation-Level Stratified
cells.append(md(
"## M.5: Obfuscation-Level Stratified Correlations\n"
"\n"
"Does human-model agreement change at higher obfuscation? Per-level correlations."
))

cells.append(code(
'# Human (all) vs each model at each obfuscation level\n'
'level_cors <- list()\n'
'for (lev in OBF_LEVELS) {\n'
'  h_lev <- human_task_acc %>% filter(obf_level == lev)\n'
'  m_lev <- model_df %>%\n'
'    filter(condition == "BASELINE", obfuscation_level == lev) %>%\n'
'    group_by(task_key, display_name) %>%\n'
'    summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    m_sub <- m_lev %>% filter(display_name == mn)\n'
'    merged <- inner_join(h_lev, m_sub, by = "task_key")\n'
'    r <- safe_spearman(merged$human_accuracy, merged$acc)\n'
'    level_cors <- c(level_cors, list(r %>% mutate(\n'
'      var_x = "Human(all)", var_y = mn, category = paste0("ByLevel_", lev),\n'
'      obf_level = lev)))\n'
'    all_cors <<- c(all_cors, list(r %>% mutate(\n'
'      var_x = "Human(all)", var_y = mn, category = paste0("ByLevel_", lev))))\n'
'  }\n'
'}\n'
'\n'
'lev_df <- bind_rows(level_cors) %>%\n'
'  mutate(obf_level = factor(obf_level, levels = OBF_LEVELS))\n'
'\n'
'ggplot(lev_df, aes(x = obf_level, y = rho, color = var_y, group = var_y)) +\n'
'  geom_line(linewidth = 1) + geom_point(size = 3) +\n'
'  geom_hline(yintercept = 0, linetype = "dashed") +\n'
'  labs(title = "Human-Model Correlation by Obfuscation Level",\n'
'       subtitle = "Does agreement strengthen or weaken at higher obfuscation?",\n'
'       x = "Obfuscation Level", y = "Spearman rho", color = "Model") +\n'
'  theme(legend.position = "right")'
))

# M.6: Complexity-Accuracy Expanded
cells.append(md(
"## M.6: Complexity-Accuracy Correlations (Expanded)\n"
"\n"
"12 complexity metrics x {Human(all), Human(Beg/Int/Exp), 8 models} x {overall, JS, Python}."
))

cells.append(code(
'complexity_cols <- c("code_chars", "line_count", "cyclomatic_complexity",\n'
'  "halstead_volume", "halstead_difficulty", "halstead_effort",\n'
'  "maintainability_index", "max_nesting_depth", "avg_identifier_len", "cognitive_complexity")\n'
'\n'
'# Build per-task accuracy for all agents by language\n'
'agents <- list()\n'
'agents[["Human(all)"]] <- human_task_acc %>% select(task_key, language, acc = human_accuracy)\n'
'for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'  agents[[paste0("Human(", elev, ")")]] <- human_exp_acc %>%\n'
'    filter(exp_label == elev) %>% select(task_key, language, acc = accuracy)\n'
'}\n'
'for (mn in model_names) {\n'
'  agents[[mn]] <- model_baseline_acc %>%\n'
'    filter(display_name == mn) %>%\n'
'    mutate(language = str_to_title(str_extract(task_key, "^[^/]+"))) %>%\n'
'    select(task_key, language, acc = model_accuracy)\n'
'}\n'
'\n'
'cmplx_cors <- list()\n'
'for (ag_name in names(agents)) {\n'
'  for (lang in c(NA, "JavaScript", "Python")) {\n'
'    ag <- agents[[ag_name]]\n'
'    if (!is.na(lang)) ag <- ag %>% filter(language == lang)\n'
'    merged <- ag %>% inner_join(code_metrics, by = "task_key")\n'
'    for (metric in complexity_cols) {\n'
'      r <- safe_spearman(merged[[metric]], merged$acc)\n'
'      lang_lbl <- ifelse(is.na(lang), "Overall", lang)\n'
'      cmplx_cors <- c(cmplx_cors, list(r %>% mutate(\n'
'        var_x = metric, var_y = ag_name, category = paste0("Complexity_", lang_lbl))))\n'
'      all_cors <<- c(all_cors, list(r %>% mutate(\n'
'        var_x = metric, var_y = ag_name, category = paste0("Complexity_", lang_lbl))))\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'cmplx_df <- bind_rows(cmplx_cors)\n'
'cat("Complexity correlations computed:", nrow(cmplx_df), "\\n")\n'
'\n'
'# Large heatmap (overall)\n'
'options(repr.plot.width = 16, repr.plot.height = 8)\n'
'cmplx_overall <- cmplx_df %>% filter(category == "Complexity_Overall")\n'
'ggplot(cmplx_overall, aes(x = var_y, y = var_x, fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "", sprintf("%.2f", rho))), size = 2.5) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Complexity-Accuracy Spearman: All Agents x 10 Metrics",\n'
'       x = "Agent", y = "Complexity Metric") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 8))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# Complexity by language facet
cells.append(code(
'cmplx_lang <- cmplx_df %>% filter(category %in% c("Complexity_JavaScript", "Complexity_Python")) %>%\n'
'  mutate(language = str_remove(category, "Complexity_"))\n'
'\n'
'if (nrow(cmplx_lang) > 0) {\n'
'  options(repr.plot.width = 16, repr.plot.height = 12)\n'
'  ggplot(cmplx_lang, aes(x = var_y, y = var_x, fill = rho)) +\n'
'    geom_tile(color = "white") +\n'
'    geom_text(aes(label = ifelse(is.na(rho), "", sprintf("%.2f", rho))), size = 2.2) +\n'
'    scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                         midpoint = 0, na.value = "grey90") +\n'
'    facet_wrap(~language, ncol = 1) +\n'
'    labs(title = "Complexity-Accuracy Spearman by Language",\n'
'         x = "Agent", y = "Complexity Metric") +\n'
'    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 7))\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}'
))

# M.7: Reasoning Effort Correlations
cells.append(md(
"## M.7: Reasoning Effort Correlations\n"
"\n"
"Does human response time predict model CoT length? Does effort track accuracy?"
))

cells.append(code(
'# Human time vs model CoT/generation time\n'
'effort_cors <- list()\n'
'for (mn in model_names) {\n'
'  me <- model_effort %>% filter(display_name == mn)\n'
'  merged <- inner_join(human_time, me, by = "task_key")\n'
'  # Time vs CoT\n'
'  r1 <- safe_spearman(merged$mean_time, merged$mean_cot)\n'
'  effort_cors <- c(effort_cors, list(r1 %>% mutate(\n'
'    var_x = "HumanTime", var_y = paste0(mn, "_CoT"), category = "Effort_TimeVsCoT")))\n'
'  # Time vs gen time\n'
'  r2 <- safe_spearman(merged$mean_time, merged$mean_gen_time)\n'
'  effort_cors <- c(effort_cors, list(r2 %>% mutate(\n'
'    var_x = "HumanTime", var_y = paste0(mn, "_GenTime"), category = "Effort_TimeVsGenTime")))\n'
'}\n'
'\n'
'# Accuracy vs effort (per-task)\n'
'for (mn in model_names) {\n'
'  me <- model_effort %>% filter(display_name == mn)\n'
'  m_acc <- model_baseline_acc %>% filter(display_name == mn)\n'
'  merged <- inner_join(m_acc, me, by = c("task_key", "display_name"))\n'
'  r <- safe_spearman(merged$model_accuracy, merged$mean_cot)\n'
'  effort_cors <- c(effort_cors, list(r %>% mutate(\n'
'    var_x = paste0(mn, "_acc"), var_y = paste0(mn, "_CoT"), category = "Effort_AccVsCoT")))\n'
'}\n'
'\n'
'# Human accuracy vs time\n'
'hm <- inner_join(human_task_acc, human_time, by = "task_key")\n'
'r <- safe_spearman(hm$human_accuracy, hm$mean_time)\n'
'effort_cors <- c(effort_cors, list(r %>% mutate(\n'
'  var_x = "Human_acc", var_y = "Human_time", category = "Effort_HumanAccVsTime")))\n'
'\n'
'all_cors <<- c(all_cors, effort_cors)\n'
'effort_df <- bind_rows(effort_cors)\n'
'\n'
'cat("\\n=== Reasoning Effort Correlations ===\\n")\n'
'effort_df %>%\n'
'  mutate(rho = round(rho, 3), p_value = formatC(p_value, format = "e", digits = 2)) %>%\n'
'  print(n = 50)\n'
'\n'
'# Scatter: human time vs model CoT (faceted)\n'
'effort_scatter <- model_effort %>%\n'
'  inner_join(human_time, by = "task_key")\n'
'\n'
'options(repr.plot.width = 16, repr.plot.height = 10)\n'
'ggplot(effort_scatter, aes(x = mean_time, y = mean_cot)) +\n'
'  geom_point(alpha = 0.5, size = 2) +\n'
'  geom_smooth(method = "lm", se = TRUE, color = "firebrick", linewidth = 0.5) +\n'
'  facet_wrap(~display_name, ncol = 4, scales = "free_y") +\n'
'  labs(title = "Human Response Time vs Model CoT Length",\n'
'       x = "Human Mean Response Time (s)", y = "Model Mean CoT Tokens") +\n'
'  theme(legend.position = "none")\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# M.8: Condition-Stratified Human-Model Correlations
cells.append(md(
"## M.8: Condition-Stratified Human-Model Correlations\n"
"\n"
"Which prompt condition makes models most human-like?"
))

cells.append(code(
'key_conds <- c("BASELINE", "S1", "S2", "S2+", "S2_ONESHOT",\n'
'               "WM_TAX_ONESHOT", "TOKEN_UNLIMITED")\n'
'\n'
'cond_cors <- list()\n'
'for (cond in key_conds) {\n'
'  m_cond <- model_df %>%\n'
'    filter(condition == cond) %>%\n'
'    group_by(task_key, display_name) %>%\n'
'    summarise(acc = mean(correct, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    m_sub <- m_cond %>% filter(display_name == mn)\n'
'    merged <- inner_join(human_task_acc, m_sub, by = "task_key")\n'
'    r <- safe_spearman(merged$human_accuracy, merged$acc)\n'
'    cond_cors <- c(cond_cors, list(r %>% mutate(\n'
'      var_x = cond, var_y = mn, category = "ConditionVsHuman")))\n'
'  }\n'
'}\n'
'all_cors <<- c(all_cors, cond_cors)\n'
'cond_df <- bind_rows(cond_cors)\n'
'\n'
'# Heatmap: condition x model\n'
'options(repr.plot.width = 12, repr.plot.height = 7)\n'
'ggplot(cond_df, aes(x = var_y, y = factor(var_x, levels = rev(key_conds)), fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 3.5) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Condition-Stratified Human-Model Correlation",\n'
'       subtitle = "Which prompt condition makes each model most aligned with human accuracy?",\n'
'       x = "Model", y = "Condition", fill = "Spearman rho") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)\n'
'\n'
'# Best condition per model\n'
'best_cond <- cond_df %>%\n'
'  group_by(var_y) %>%\n'
'  slice_max(rho, n = 1, with_ties = FALSE) %>%\n'
'  ungroup() %>%\n'
'  select(model = var_y, best_condition = var_x, rho)\n'
'cat("\\n=== Best Condition per Model (highest rho with human) ===\\n")\n'
'print(best_cond, n = 20)'
))

# M.9: Grand Correlation Summary
cells.append(md(
"## M.9: Grand Correlation Summary\n"
"\n"
"Aggregated view of all computed Spearman correlations across every dimension."
))

cells.append(code(
'master_catalog <- bind_rows(all_cors)\n'
'cat("\\nTotal correlations computed:", nrow(master_catalog), "\\n\\n")\n'
'\n'
'# Summary by category\n'
'cat_summary <- master_catalog %>%\n'
'  group_by(category) %>%\n'
'  summarise(\n'
'    count = n(),\n'
'    mean_rho = mean(rho, na.rm = TRUE),\n'
'    median_rho = median(rho, na.rm = TRUE),\n'
'    min_rho = min(rho, na.rm = TRUE),\n'
'    max_rho = max(rho, na.rm = TRUE),\n'
'    n_significant = sum(p_value < 0.05, na.rm = TRUE),\n'
'    .groups = "drop"\n'
'  ) %>%\n'
'  arrange(desc(median_rho))\n'
'\n'
'cat("=== Category Summary ===\\n")\n'
'print(cat_summary, n = 40, width = Inf)\n'
'\n'
'# Forest plot: key correlations\n'
'key_entries <- master_catalog %>%\n'
'  filter(category %in% c("ConditionVsHuman", "ByLevel_L0", "ByLevel_L3",\n'
'                          "HumanExp_Overall", "Effort_TimeVsCoT")) %>%\n'
'  filter(!is.na(rho)) %>%\n'
'  mutate(label = paste(var_x, "vs", var_y))\n'
'\n'
'if (nrow(key_entries) > 0) {\n'
'  options(repr.plot.width = 14, repr.plot.height = max(6, nrow(key_entries) * 0.2))\n'
'  ggplot(key_entries, aes(x = rho, y = fct_reorder(label, rho), color = category)) +\n'
'    geom_point(size = 3) +\n'
'    geom_vline(xintercept = 0, linetype = "dashed") +\n'
'    labs(title = "Forest Plot: Key Spearman Correlations",\n'
'         x = "Spearman rho", y = NULL, color = "Category") +\n'
'    theme(legend.position = "right")\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}\n'
'\n'
'# Ranked: most human-like model overall\n'
'human_like <- master_catalog %>%\n'
'  filter(var_x == "Human(all)" | str_starts(category, "ConditionVsHuman")) %>%\n'
'  filter(!is.na(rho)) %>%\n'
'  group_by(model = var_y) %>%\n'
'  summarise(mean_rho = mean(rho, na.rm = TRUE),\n'
'            max_rho = max(rho, na.rm = TRUE),\n'
'            n_cors = n(), .groups = "drop") %>%\n'
'  arrange(desc(mean_rho))\n'
'\n'
'cat("\\n=== Most Human-Like Models (ranked by mean rho across all comparisons) ===\\n")\n'
'print(human_like, n = 20)\n'
'\n'
'# Save catalog\n'
'write_csv(master_catalog, file.path(RESULTS_DIR, "spearman_master_catalog.csv"))\n'
'cat("\\nSaved master catalog to:", file.path(RESULTS_DIR, "spearman_master_catalog.csv"), "\\n")'
))

# ═══════════════════════════════════════════════════════════════════════════
# PART N: CoT / REASONING EFFORT DEEP CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

cells.append(md(
"---\n"
"# Part N: CoT / Reasoning Effort Deep Correlation Analysis\n"
"\n"
"Deep dive into correlations between model CoT reasoning trace length, human response\n"
"time, accuracy, perplexity, and entropy -- stratified by experience level, model type,\n"
"language, obfuscation, and code complexity."
))

# ── N.0: Extended Data Preparation ──────────────────────────────────────────
cells.append(md("## N.0: Extended Data Preparation"))

cells.append(code(
'# Join timing data with experience levels\n'
'time_exp_df <- time_df %>%\n'
'  left_join(proficiency_table, by = "netid") %>%\n'
'  mutate(\n'
'    relevant_exp = ifelse(language == "JavaScript", JavaScriptExp, PythonExp),\n'
'    exp_label = factor(\n'
'      case_when(relevant_exp == 1 ~ "Beginner",\n'
'                relevant_exp == 2 ~ "Intermediate",\n'
'                relevant_exp == 3 ~ "Expert"),\n'
'      levels = c("Beginner", "Intermediate", "Expert"))\n'
'  )\n'
'\n'
'# Per-task mean response time BY experience group\n'
'human_time_exp <- time_exp_df %>%\n'
'  group_by(task_key, language, obf_level, exp_label) %>%\n'
'  summarise(mean_time = mean(question_time, na.rm = TRUE), .groups = "drop")\n'
'\n'
'# Expanded model effort: per-task CoT, gen_time, entropy, perplexity\n'
'model_effort_full <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(task_key, display_name, model_type, size_cat) %>%\n'
'  summarise(\n'
'    mean_cot       = mean(cot_token_count, na.rm = TRUE),\n'
'    mean_cot_chars = mean(cot_char_count, na.rm = TRUE),\n'
'    mean_gen_time  = mean(generation_time_ms, na.rm = TRUE),\n'
'    mean_entropy   = mean(mean_entropy, na.rm = TRUE),\n'
'    mean_ppl       = mean(median_ppl, na.rm = TRUE),\n'
'    .groups = "drop"\n'
'  )\n'
'\n'
'# Model effort aggregated by model_type\n'
'model_effort_type <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(task_key, model_type) %>%\n'
'  summarise(\n'
'    mean_cot      = mean(cot_token_count, na.rm = TRUE),\n'
'    mean_gen_time = mean(generation_time_ms, na.rm = TRUE),\n'
'    .groups = "drop"\n'
'  )\n'
'\n'
'cat("Time+experience data:", nrow(time_exp_df), "rows\\n")\n'
'cat("Human time by experience:", nrow(human_time_exp), "rows\\n")\n'
'cat("Model effort full:", nrow(model_effort_full), "rows\\n")\n'
'cat("Model effort by type:", nrow(model_effort_type), "rows\\n")'
))

# ── N.1: CoT Length vs Human Response Time ──────────────────────────────────
cells.append(md(
"## N.1: CoT Length vs Human Response Time -- Stratified\n"
"\n"
"Do tasks that take humans longer also produce longer model reasoning traces?"
))

cells.append(code(
'n1_cors <- list()\n'
'\n'
'# By experience level (3 x 8)\n'
'for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'  ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    merged <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_cot)\n'
'    n1_cors <- c(n1_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", elev), var_y = paste0(mn, "_CoT"),\n'
'      category = "N1_TimeVsCoT_ByExp")))\n'
'  }\n'
'}\n'
'\n'
'# By language (2 x 8)\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  ht <- human_time_exp %>% filter(language == lang) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    merged <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_cot)\n'
'    n1_cors <- c(n1_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", lang), var_y = paste0(mn, "_CoT"),\n'
'      category = "N1_TimeVsCoT_ByLang")))\n'
'  }\n'
'}\n'
'\n'
'# By obfuscation level (5 x 8)\n'
'for (lev in OBF_LEVELS) {\n'
'  ht <- human_time_exp %>% filter(obf_level == lev) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    merged <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_cot)\n'
'    n1_cors <- c(n1_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", lev), var_y = paste0(mn, "_CoT"),\n'
'      category = "N1_TimeVsCoT_ByObf", obf_level = lev)))\n'
'  }\n'
'}\n'
'\n'
'# By model type aggregate (3 overall + 3x3 by experience)\n'
'for (mt in c("Reasoning", "Coder", "Instruct")) {\n'
'  mt_eff <- model_effort_type %>% filter(model_type == mt)\n'
'  r <- safe_spearman(\n'
'    (inner_join(human_time, mt_eff, by = "task_key"))$mean_time,\n'
'    (inner_join(human_time, mt_eff, by = "task_key"))$mean_cot)\n'
'  n1_cors <- c(n1_cors, list(r %>% mutate(\n'
'    var_x = "Time_All", var_y = paste0(mt, "_CoT"), category = "N1_TimeVsCoT_ByModelType")))\n'
'  for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'    ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'      group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'    merged <- inner_join(ht, mt_eff, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_cot)\n'
'    n1_cors <- c(n1_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", elev), var_y = paste0(mt, "_CoT"),\n'
'      category = "N1_TimeVsCoT_ByModelType")))\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n1_cors)\n'
'n1_df <- bind_rows(n1_cors)\n'
'cat("N.1 correlations:", nrow(n1_df), "\\n")\n'
'\n'
'# Heatmap: experience x model\n'
'n1_exp <- n1_df %>% filter(category == "N1_TimeVsCoT_ByExp") %>%\n'
'  mutate(exp = str_remove(var_x, "Time_"),\n'
'         model = str_remove(var_y, "_CoT"),\n'
'         exp = factor(exp, levels = c("Beginner", "Intermediate", "Expert")))\n'
'\n'
'options(repr.plot.width = 13, repr.plot.height = 6)\n'
'ggplot(n1_exp, aes(x = model, y = exp, fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 3.5) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Human Response Time vs Model CoT Length (by Experience)",\n'
'       x = "Model", y = "Experience", fill = "rho") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# N.1 line plot: rho across obfuscation
cells.append(code(
'n1_obf <- n1_df %>% filter(category == "N1_TimeVsCoT_ByObf") %>%\n'
'  mutate(model = str_remove(var_y, "_CoT"),\n'
'         obf_level = factor(obf_level, levels = OBF_LEVELS))\n'
'\n'
'ggplot(n1_obf, aes(x = obf_level, y = rho, color = model, group = model)) +\n'
'  geom_line(linewidth = 1) + geom_point(size = 3) +\n'
'  geom_hline(yintercept = 0, linetype = "dashed") +\n'
'  labs(title = "Time-CoT Correlation by Obfuscation Level",\n'
'       subtitle = "Does the time-CoT link strengthen at higher obfuscation?",\n'
'       x = "Obfuscation Level", y = "Spearman rho", color = "Model") +\n'
'  theme(legend.position = "right")'
))

# ── N.2: CoT Length vs Accuracy ─────────────────────────────────────────────
cells.append(md(
"## N.2: CoT Length vs Accuracy -- Stratified\n"
"\n"
"Does longer model reasoning improve accuracy? Does human deliberation time predict success?"
))

cells.append(code(
'n2_cors <- list()\n'
'\n'
'# Model CoT vs model accuracy, split by language (2 x 8)\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  for (mn in model_names) {\n'
'    sub <- model_df %>%\n'
'      filter(condition == "BASELINE", str_to_title(language) == lang, display_name == mn) %>%\n'
'      group_by(task_key) %>%\n'
'      summarise(acc = mean(correct, na.rm = TRUE),\n'
'                cot = mean(cot_token_count, na.rm = TRUE), .groups = "drop")\n'
'    r <- safe_spearman(sub$cot, sub$acc)\n'
'    n2_cors <- c(n2_cors, list(r %>% mutate(\n'
'      var_x = paste0(mn, "_CoT"), var_y = paste0(mn, "_acc"),\n'
'      category = paste0("N2_CoTvsAcc_", lang))))\n'
'  }\n'
'}\n'
'\n'
'# Model CoT vs model accuracy, split by obfuscation (5 x 8)\n'
'for (lev in OBF_LEVELS) {\n'
'  for (mn in model_names) {\n'
'    sub <- model_df %>%\n'
'      filter(condition == "BASELINE", obfuscation_level == lev, display_name == mn) %>%\n'
'      group_by(task_key) %>%\n'
'      summarise(acc = mean(correct, na.rm = TRUE),\n'
'                cot = mean(cot_token_count, na.rm = TRUE), .groups = "drop")\n'
'    r <- safe_spearman(sub$cot, sub$acc)\n'
'    n2_cors <- c(n2_cors, list(r %>% mutate(\n'
'      var_x = paste0(mn, "_CoT"), var_y = paste0(mn, "_acc"),\n'
'      category = paste0("N2_CoTvsAcc_", lev))))\n'
'  }\n'
'}\n'
'\n'
'# Human time vs human accuracy, split by experience (3) and language (2x3)\n'
'for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'  sub_h <- time_exp_df %>% filter(exp_label == elev)\n'
'  sub_acc <- sub_h %>%\n'
'    mutate(is_correct = tolower(manual_status) == "correct") %>%\n'
'    group_by(task_key) %>%\n'
'    summarise(acc = mean(is_correct, na.rm = TRUE),\n'
'              mean_time = mean(question_time, na.rm = TRUE), .groups = "drop")\n'
'  r <- safe_spearman(sub_acc$mean_time, sub_acc$acc)\n'
'  n2_cors <- c(n2_cors, list(r %>% mutate(\n'
'    var_x = paste0("Time_", elev), var_y = paste0("HumanAcc_", elev),\n'
'    category = "N2_HumanTimeVsAcc_ByExp")))\n'
'  for (lang in c("JavaScript", "Python")) {\n'
'    sub_l <- sub_h %>% filter(language == lang) %>%\n'
'      mutate(is_correct = tolower(manual_status) == "correct") %>%\n'
'      group_by(task_key) %>%\n'
'      summarise(acc = mean(is_correct, na.rm = TRUE),\n'
'                mean_time = mean(question_time, na.rm = TRUE), .groups = "drop")\n'
'    r <- safe_spearman(sub_l$mean_time, sub_l$acc)\n'
'    n2_cors <- c(n2_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", elev, "_", lang),\n'
'      var_y = paste0("HumanAcc_", elev, "_", lang),\n'
'      category = "N2_HumanTimeVsAcc_ByExpLang")))\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n2_cors)\n'
'n2_df <- bind_rows(n2_cors)\n'
'cat("N.2 correlations:", nrow(n2_df), "\\n")\n'
'\n'
'# Faceted scatter: CoT vs accuracy per model, colored by obf\n'
'cot_acc_scatter <- model_df %>%\n'
'  filter(condition == "BASELINE") %>%\n'
'  group_by(task_key, display_name, obfuscation_level) %>%\n'
'  summarise(acc = mean(correct, na.rm = TRUE),\n'
'            cot = mean(cot_token_count, na.rm = TRUE), .groups = "drop") %>%\n'
'  mutate(obf_level = factor(obfuscation_level, levels = OBF_LEVELS))\n'
'\n'
'options(repr.plot.width = 16, repr.plot.height = 10)\n'
'ggplot(cot_acc_scatter, aes(x = cot, y = acc, color = obf_level)) +\n'
'  geom_point(alpha = 0.5, size = 2) +\n'
'  geom_smooth(method = "lm", se = FALSE, linewidth = 0.5) +\n'
'  facet_wrap(~display_name, ncol = 4, scales = "free_x") +\n'
'  scale_color_brewer(palette = "RdYlGn", direction = -1) +\n'
'  labs(title = "Model CoT Length vs Accuracy (by obfuscation)",\n'
'       x = "Mean CoT Token Count", y = "Accuracy", color = "Obf Level") +\n'
'  theme(legend.position = "bottom")\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ── N.3: Human Time vs Model Generation Time ───────────────────────────────
cells.append(md(
"## N.3: Human Time vs Model Generation Time -- Stratified\n"
"\n"
"Does the wall-clock time humans need correlate with model generation time?"
))

cells.append(code(
'n3_cors <- list()\n'
'\n'
'# By experience (3 x 8)\n'
'for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'  ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    merged <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_gen_time)\n'
'    n3_cors <- c(n3_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", elev), var_y = paste0(mn, "_GenTime"),\n'
'      category = "N3_TimeVsGenTime_ByExp")))\n'
'  }\n'
'}\n'
'\n'
'# By model type aggregate (3 x 3)\n'
'for (mt in c("Reasoning", "Coder", "Instruct")) {\n'
'  mt_eff <- model_effort_type %>% filter(model_type == mt)\n'
'  for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'    ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'      group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'    merged <- inner_join(ht, mt_eff, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_gen_time)\n'
'    n3_cors <- c(n3_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", elev), var_y = paste0(mt, "_GenTime"),\n'
'      category = "N3_TimeVsGenTime_ByModelType")))\n'
'  }\n'
'}\n'
'\n'
'# By language (2 x 8)\n'
'for (lang in c("JavaScript", "Python")) {\n'
'  ht <- human_time_exp %>% filter(language == lang) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    merged <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(merged$mean_time, merged$mean_gen_time)\n'
'    n3_cors <- c(n3_cors, list(r %>% mutate(\n'
'      var_x = paste0("Time_", lang), var_y = paste0(mn, "_GenTime"),\n'
'      category = "N3_TimeVsGenTime_ByLang")))\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n3_cors)\n'
'n3_df <- bind_rows(n3_cors)\n'
'cat("N.3 correlations:", nrow(n3_df), "\\n")\n'
'\n'
'# Heatmap: experience x model\n'
'n3_exp <- n3_df %>% filter(category == "N3_TimeVsGenTime_ByExp") %>%\n'
'  mutate(exp = str_remove(var_x, "Time_"),\n'
'         model = str_remove(var_y, "_GenTime"),\n'
'         exp = factor(exp, levels = c("Beginner", "Intermediate", "Expert")))\n'
'\n'
'options(repr.plot.width = 13, repr.plot.height = 6)\n'
'ggplot(n3_exp, aes(x = model, y = exp, fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 3.5) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Human Response Time vs Model Generation Time (by Experience)",\n'
'       x = "Model", y = "Experience", fill = "rho") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ── N.4: Effort-Accuracy Alignment ─────────────────────────────────────────
cells.append(md(
"## N.4: Effort-Accuracy Alignment\n"
"\n"
"When humans take longer, does that predict where models need more reasoning?\n"
"Do easy-for-humans tasks require less model CoT?"
))

cells.append(code(
'n4_cors <- list()\n'
'\n'
'for (elev in c(NA, "Beginner", "Intermediate", "Expert")) {\n'
'  exp_lbl <- ifelse(is.na(elev), "All", elev)\n'
'  if (is.na(elev)) {\n'
'    ht <- human_time\n'
'    ha <- human_task_acc %>% select(task_key, human_accuracy)\n'
'  } else {\n'
'    ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'      group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'    ha <- human_exp_acc %>% filter(exp_label == elev) %>%\n'
'      select(task_key, human_accuracy = accuracy)\n'
'  }\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    ma <- model_baseline_acc %>% filter(display_name == mn) %>%\n'
'      select(task_key, model_accuracy)\n'
'\n'
'    # Human time rank vs model CoT rank\n'
'    m1 <- inner_join(ht, me, by = "task_key")\n'
'    r <- safe_spearman(m1$mean_time, m1$mean_cot)\n'
'    n4_cors <- c(n4_cors, list(r %>% mutate(\n'
'      var_x = paste0("TimeRank_", exp_lbl), var_y = paste0(mn, "_CoTRank"),\n'
'      category = "N4_TimeRankVsCoTRank")))\n'
'\n'
'    # Human time rank vs model accuracy rank\n'
'    m2 <- inner_join(ht, ma, by = "task_key")\n'
'    r <- safe_spearman(m2$mean_time, m2$model_accuracy)\n'
'    n4_cors <- c(n4_cors, list(r %>% mutate(\n'
'      var_x = paste0("TimeRank_", exp_lbl), var_y = paste0(mn, "_AccRank"),\n'
'      category = "N4_TimeRankVsModelAcc")))\n'
'\n'
'    # Human accuracy vs model CoT\n'
'    m3 <- inner_join(ha, me, by = "task_key")\n'
'    r <- safe_spearman(m3$human_accuracy, m3$mean_cot)\n'
'    n4_cors <- c(n4_cors, list(r %>% mutate(\n'
'      var_x = paste0("HumanAcc_", exp_lbl), var_y = paste0(mn, "_CoT"),\n'
'      category = "N4_HumanAccVsCoT")))\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n4_cors)\n'
'n4_df <- bind_rows(n4_cors)\n'
'cat("N.4 correlations:", nrow(n4_df), "\\n")\n'
'\n'
'# Scatter: human time vs model CoT for best & worst model, colored by experience\n'
'best_mn <- n4_df %>% filter(category == "N4_TimeRankVsCoTRank", var_x == "TimeRank_All") %>%\n'
'  slice_max(rho, n = 1) %>% pull(var_y) %>% str_remove("_CoTRank")\n'
'worst_mn <- n4_df %>% filter(category == "N4_TimeRankVsCoTRank", var_x == "TimeRank_All") %>%\n'
'  filter(!is.na(rho)) %>% slice_min(rho, n = 1) %>% pull(var_y) %>% str_remove("_CoTRank")\n'
'\n'
'scatter_4 <- model_effort_full %>%\n'
'  filter(display_name %in% c(best_mn, worst_mn)) %>%\n'
'  inner_join(human_time_exp %>%\n'
'    group_by(task_key, exp_label) %>%\n'
'    summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop"),\n'
'    by = "task_key")\n'
'\n'
'options(repr.plot.width = 14, repr.plot.height = 7)\n'
'ggplot(scatter_4, aes(x = mean_time, y = mean_cot, color = exp_label)) +\n'
'  geom_point(alpha = 0.6, size = 2.5) +\n'
'  geom_smooth(method = "lm", se = TRUE, linewidth = 0.5) +\n'
'  facet_wrap(~display_name, ncol = 2, scales = "free") +\n'
'  scale_color_manual(values = EXP_COLORS) +\n'
'  labs(title = "Human Time vs Model CoT: Best & Worst Aligned Models",\n'
'       x = "Human Mean Response Time (s)", y = "Model Mean CoT Tokens",\n'
'       color = "Experience") +\n'
'  theme(legend.position = "bottom")\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ── N.5: Perplexity and Entropy Correlations ────────────────────────────────
cells.append(md(
"## N.5: Perplexity and Entropy Correlations\n"
"\n"
"Do model uncertainty measures (perplexity, entropy) predict human difficulty?"
))

cells.append(code(
'n5_cors <- list()\n'
'model_metrics <- c("mean_ppl", "mean_entropy", "mean_cot")\n'
'human_vars <- list(\n'
'  list(name = "HumanAcc_All", data = human_task_acc, col = "human_accuracy"),\n'
'  list(name = "HumanTime_All", data = human_time, col = "mean_time")\n'
')\n'
'\n'
'# Per model x metric x human_var\n'
'for (mn in model_names) {\n'
'  me <- model_effort_full %>% filter(display_name == mn)\n'
'  for (metric in model_metrics) {\n'
'    for (hv in human_vars) {\n'
'      merged <- inner_join(hv$data, me, by = "task_key")\n'
'      r <- safe_spearman(merged[[metric]], merged[[hv$col]])\n'
'      n5_cors <- c(n5_cors, list(r %>% mutate(\n'
'        var_x = paste0(mn, "_", metric), var_y = hv$name,\n'
'        category = "N5_ModelMetricVsHuman")))\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'# Stratified by experience\n'
'for (elev in c("Beginner", "Intermediate", "Expert")) {\n'
'  ht <- human_time_exp %>% filter(exp_label == elev) %>%\n'
'    group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  ha <- human_exp_acc %>% filter(exp_label == elev) %>%\n'
'    select(task_key, accuracy)\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    for (metric in model_metrics) {\n'
'      # vs time\n'
'      m1 <- inner_join(ht, me, by = "task_key")\n'
'      r <- safe_spearman(m1[[metric]], m1$mean_time)\n'
'      n5_cors <- c(n5_cors, list(r %>% mutate(\n'
'        var_x = paste0(mn, "_", metric), var_y = paste0("Time_", elev),\n'
'        category = "N5_ModelMetricVsHuman_ByExp")))\n'
'      # vs accuracy\n'
'      m2 <- inner_join(ha, me, by = "task_key")\n'
'      r <- safe_spearman(m2[[metric]], m2$accuracy)\n'
'      n5_cors <- c(n5_cors, list(r %>% mutate(\n'
'        var_x = paste0(mn, "_", metric), var_y = paste0("Acc_", elev),\n'
'        category = "N5_ModelMetricVsHuman_ByExp")))\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n5_cors)\n'
'n5_df <- bind_rows(n5_cors)\n'
'cat("N.5 correlations:", nrow(n5_df), "\\n")\n'
'\n'
'# Heatmap: model x metric vs human variables\n'
'n5_overall <- n5_df %>% filter(category == "N5_ModelMetricVsHuman") %>%\n'
'  mutate(model_metric = var_x, human_var = var_y)\n'
'\n'
'options(repr.plot.width = 16, repr.plot.height = 7)\n'
'ggplot(n5_overall, aes(x = human_var, y = model_metric, fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "NA", sprintf("%.2f", rho))), size = 2.5) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Model Uncertainty Metrics vs Human Variables",\n'
'       x = "Human Variable", y = "Model x Metric") +\n'
'  theme(axis.text.y = element_text(size = 7))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ── N.6: Complexity-Effort Triangle ─────────────────────────────────────────
cells.append(md(
"## N.6: Complexity-Effort Triangle\n"
"\n"
"Do complex snippets cause longer human times AND longer model CoT?"
))

cells.append(code(
'complexity_cols <- c("code_chars", "line_count", "cyclomatic_complexity",\n'
'  "halstead_volume", "halstead_difficulty", "halstead_effort",\n'
'  "maintainability_index", "max_nesting_depth", "avg_identifier_len", "cognitive_complexity")\n'
'\n'
'n6_cors <- list()\n'
'\n'
'for (lang in c(NA, "JavaScript", "Python")) {\n'
'  lang_lbl <- ifelse(is.na(lang), "Overall", lang)\n'
'\n'
'  # Human time\n'
'  ht <- if (is.na(lang)) human_time else {\n'
'    human_time_exp %>% filter(language == lang) %>%\n'
'      group_by(task_key) %>% summarise(mean_time = mean(mean_time, na.rm = TRUE), .groups = "drop")\n'
'  }\n'
'  m_ht <- inner_join(ht, code_metrics, by = "task_key")\n'
'  for (metric in complexity_cols) {\n'
'    r <- safe_spearman(m_ht[[metric]], m_ht$mean_time)\n'
'    n6_cors <- c(n6_cors, list(r %>% mutate(\n'
'      var_x = metric, var_y = "HumanTime",\n'
'      category = paste0("N6_ComplexVsEffort_", lang_lbl))))\n'
'  }\n'
'\n'
'  # Model CoT and gen time per model\n'
'  for (mn in model_names) {\n'
'    me <- model_effort_full %>% filter(display_name == mn)\n'
'    if (!is.na(lang)) {\n'
'      me <- me %>% filter(str_to_title(str_extract(task_key, "^[^/]+")) == lang)\n'
'    }\n'
'    m_me <- inner_join(me, code_metrics, by = "task_key")\n'
'    for (metric in complexity_cols) {\n'
'      r1 <- safe_spearman(m_me[[metric]], m_me$mean_cot)\n'
'      n6_cors <- c(n6_cors, list(r1 %>% mutate(\n'
'        var_x = metric, var_y = paste0(mn, "_CoT"),\n'
'        category = paste0("N6_ComplexVsEffort_", lang_lbl))))\n'
'      r2 <- safe_spearman(m_me[[metric]], m_me$mean_gen_time)\n'
'      n6_cors <- c(n6_cors, list(r2 %>% mutate(\n'
'        var_x = metric, var_y = paste0(mn, "_GenTime"),\n'
'        category = paste0("N6_ComplexVsEffort_", lang_lbl))))\n'
'    }\n'
'  }\n'
'}\n'
'\n'
'all_cors <<- c(all_cors, n6_cors)\n'
'n6_df <- bind_rows(n6_cors)\n'
'cat("N.6 correlations:", nrow(n6_df), "\\n")\n'
'\n'
'# Heatmap: complexity metrics x {HumanTime, model_CoT per model} (overall)\n'
'n6_cot <- n6_df %>%\n'
'  filter(category == "N6_ComplexVsEffort_Overall",\n'
'         str_detect(var_y, "CoT$|^HumanTime$"))\n'
'\n'
'options(repr.plot.width = 16, repr.plot.height = 8)\n'
'ggplot(n6_cot, aes(x = var_y, y = var_x, fill = rho)) +\n'
'  geom_tile(color = "white") +\n'
'  geom_text(aes(label = ifelse(is.na(rho), "", sprintf("%.2f", rho))), size = 2.3) +\n'
'  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b",\n'
'                       midpoint = 0, na.value = "grey90") +\n'
'  labs(title = "Complexity vs Effort: Human Time & Model CoT",\n'
'       subtitle = "Do complex snippets cause both longer human times and longer model reasoning?",\n'
'       x = "Agent / Effort Metric", y = "Complexity Metric") +\n'
'  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 8))\n'
'options(repr.plot.width = 14, repr.plot.height = 8)'
))

# ── N.7: Statistical Summary and Forest Plot ────────────────────────────────
cells.append(md(
"## N.7: Part N Summary\n"
"\n"
"Aggregated view of all Part N effort correlations, merged into the master catalog."
))

cells.append(code(
'# Merge all Part N into master catalog\n'
'master_catalog <- bind_rows(all_cors)\n'
'n_part <- master_catalog %>% filter(str_starts(category, "N"))\n'
'cat("\\nPart N correlations:", nrow(n_part), "\\n")\n'
'cat("Total master catalog:", nrow(master_catalog), "\\n\\n")\n'
'\n'
'# Category summary for Part N\n'
'n_cat_summary <- n_part %>%\n'
'  group_by(category) %>%\n'
'  summarise(\n'
'    count = n(),\n'
'    mean_rho = round(mean(rho, na.rm = TRUE), 3),\n'
'    median_rho = round(median(rho, na.rm = TRUE), 3),\n'
'    min_rho = round(min(rho, na.rm = TRUE), 3),\n'
'    max_rho = round(max(rho, na.rm = TRUE), 3),\n'
'    pct_sig = round(100 * mean(p_value < 0.05, na.rm = TRUE), 1),\n'
'    .groups = "drop"\n'
'  ) %>%\n'
'  arrange(desc(median_rho))\n'
'\n'
'cat("=== Part N Category Summary ===\\n")\n'
'print(n_cat_summary, n = 30, width = Inf)\n'
'\n'
'# Forest plot: top 30 strongest Part N correlations\n'
'top_n <- n_part %>%\n'
'  filter(!is.na(rho)) %>%\n'
'  arrange(desc(abs(rho))) %>%\n'
'  head(30) %>%\n'
'  mutate(label = paste(var_x, "vs", var_y))\n'
'\n'
'if (nrow(top_n) > 0) {\n'
'  options(repr.plot.width = 14, repr.plot.height = max(7, nrow(top_n) * 0.25))\n'
'  ggplot(top_n, aes(x = rho, y = fct_reorder(label, rho), color = category)) +\n'
'    geom_point(size = 3) +\n'
'    geom_vline(xintercept = 0, linetype = "dashed") +\n'
'    labs(title = "Forest Plot: Top 30 Strongest Part N Correlations",\n'
'         x = "Spearman rho", y = NULL, color = "Category") +\n'
'    theme(legend.position = "right",\n'
'           axis.text.y = element_text(size = 7))\n'
'  options(repr.plot.width = 14, repr.plot.height = 8)\n'
'}\n'
'\n'
'# Most human-effort-aligned model\n'
'effort_align <- n_part %>%\n'
'  filter(str_detect(category, "N1_|N3_|N4_TimeRank")) %>%\n'
'  filter(!is.na(rho)) %>%\n'
'  mutate(model = str_extract(var_y, "^[^_]+")) %>%\n'
'  group_by(model) %>%\n'
'  summarise(mean_rho = mean(rho, na.rm = TRUE),\n'
'            median_rho = median(rho, na.rm = TRUE),\n'
'            n_cors = n(), .groups = "drop") %>%\n'
'  arrange(desc(mean_rho))\n'
'\n'
'cat("\\n=== Most Human-Effort-Aligned Models ===\\n")\n'
'print(effort_align, n = 20)\n'
'\n'
'# Save updated master catalog\n'
'write_csv(master_catalog, file.path(RESULTS_DIR, "spearman_master_catalog.csv"))\n'
'cat("\\nSaved master catalog:", nrow(master_catalog), "rows to",\n'
'    file.path(RESULTS_DIR, "spearman_master_catalog.csv"), "\\n")'
))

# ═══════════════════════════════════════════════════════════════════════════
# WRITE NOTEBOOK
# ═══════════════════════════════════════════════════════════════════════════

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "R",
            "language": "R",
            "name": "ir"
        },
        "language_info": {
            "name": "R"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

output_path = os.path.join(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"),
    "human_vs_model_comparison_v3.ipynb"
)
with open(output_path, 'w') as f:
    json.dump(nb, f, indent=2)
print(f"SUCCESS: Notebook generated at {output_path}")
print(f"  Cells: {len(cells)} ({sum(1 for c in cells if c['cell_type'] == 'markdown')} markdown, "
      f"{sum(1 for c in cells if c['cell_type'] == 'code')} code)")
