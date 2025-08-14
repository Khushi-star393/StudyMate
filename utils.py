
def format_chunks_for_display(chunks):
    lines = []
    for r in chunks:
        header = f"Chunk {r.get('chunk_id','?')}  •  Score: {r.get('_score',0):.3f}"
        lines.append(header + "\n" + r["text"])
    return "\n\n".join(lines)
