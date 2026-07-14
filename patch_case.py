import json

NB_PATH = r'e:\hyper_verge\student_pipeline.ipynb'

with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell.get('cell_type') != 'code':
        continue
    src = ''.join(cell.get('source', []))

    # 1. Add case normalization in the encode function (training)
    if 'def encode(batch):' in src and 'is_split_into_words' in src:
        new_lines = []
        for line in cell['source']:
            new_lines.append(line)
            # After the encode function definition, add lowercasing
            if 'def encode(batch):' in line:
                new_lines.append("    # Normalize tokens to lowercase for case-insensitive matching\n")
                new_lines.append("    lowered_tokens = [[t.lower() for t in toks] for toks in batch['tokens']]\n")
        # Replace batch["tokens"] with lowered_tokens in the tok() call
        cell['source'] = [
            line.replace("batch[\"tokens\"]", "lowered_tokens") if "is_split_into_words" in ''.join(new_lines[max(0,i-3):i+1]) and "batch[\"tokens\"]" in line else line
            for i, line in enumerate(new_lines)
        ]
        # Simpler approach: just do direct replacement in the tok() call
        cell['source'] = new_lines
        final_lines = []
        in_tok_call = False
        for line in cell['source']:
            if 'enc = tok(' in line:
                in_tok_call = True
            if in_tok_call and "batch[\"tokens\"]" in line:
                line = line.replace("batch[\"tokens\"]", "lowered_tokens")
                in_tok_call = False
            final_lines.append(line)
        cell['source'] = final_lines
        print('Fixed: encode() now lowercases tokens')

    # 2. Add case normalization in reconcile step (before Dataset creation)
    if 'train_ds = Dataset.from_list(train_data)' in src:
        new_lines = []
        for line in cell['source']:
            if 'train_ds = Dataset.from_list(train_data)' in line:
                new_lines.append("# Normalize all tokens to lowercase for case-insensitive learning\n")
                new_lines.append("for r in train_data:\n")
                new_lines.append("    r['tokens'] = [t.lower() for t in r['tokens']]\n")
                new_lines.append("for r in val_data:\n")
                new_lines.append("    r['tokens'] = [t.lower() for t in r['tokens']]\n")
                new_lines.append("\n")
            new_lines.append(line)
        cell['source'] = new_lines
        print('Fixed: train/val tokens normalized to lowercase before Dataset creation')

    # 3. Add case normalization in inference (tag_words_batch)
    if 'def tag_words_batch' in src and 'is_split_into_words' in src:
        new_lines = []
        for line in cell['source']:
            new_lines.append(line)
            if 'def tag_words_batch' in line:
                new_lines.append("    # Lowercase tokens for consistency with training\n")
                new_lines.append("    batch_tokens = [[t.lower() for t in toks] for toks in batch_tokens]\n")
        cell['source'] = new_lines
        print('Fixed: inference now lowercases tokens')

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print('Done.')
