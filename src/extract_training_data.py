#!/usr/bin/env python3
"""
extract_training_data.py

Extracts Jess's text from her personal archive for fine-tuning a language model.
Only extracts HER words: no other people's messages, no AI responses.

Usage:
    python extract_training_data.py [--vault PATH] [--output PATH] [--min-date YYYY-MM-DD] [--min-chars N]
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, date
from pathlib import Path


# Jess's Twitter user ID for DM extraction
JESS_TWITTER_ID = "1864156934611349504"

# Jess's name variants in Signal/conversation headers
JESS_NAMES = {"Jess Coors", "Jess", "Jessica", "Jessica Coors"}


def parse_frontmatter(text):
    """Strip YAML frontmatter from markdown file, return (frontmatter_dict, body)."""
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            fm_text = text[3:end].strip()
            body = text[end + 3:].strip()
            fm = {}
            for line in fm_text.split("\n"):
                if ":" in line:
                    key, _, val = line.partition(":")
                    fm[key.strip()] = val.strip()
            return fm, body
    return {}, text


def is_just_url(text):
    """Check if text is just a URL with no other content."""
    stripped = text.strip()
    # Single URL, possibly with t.co links
    if re.match(r'^https?://\S+$', stripped):
        return True
    return False


def clean_text(text):
    """Clean up extracted text."""
    # Remove Obsidian wiki-links but keep display text
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def extract_date(date_str):
    """Try to parse a date string, return date object or None."""
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S UTC",
                "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(date_str.strip(), fmt).date()
        except (ValueError, TypeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Twitter Posts
# ---------------------------------------------------------------------------

def parse_twitter_posts(vault_path, min_date):
    """Parse Twitter yearly files (2024.md, 2025.md, 2026.md)."""
    entries = []
    twitter_dir = vault_path / "Posts" / "Twitter"
    if not twitter_dir.exists():
        return entries

    # Process yearly aggregate files
    for fname in sorted(twitter_dir.glob("*.md")):
        if not fname.stem.isdigit():
            continue
        year = int(fname.stem)
        if year < min_date.year:
            continue

        text = fname.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        # Pattern: **YYYY-MM-DD HH:MM** optionally (metrics)
        header_pat = re.compile(
            r'^\*\*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\*\*(?:\s*\(([^)]*)\))?',
            re.MULTILINE
        )

        headers = list(header_pat.finditer(body))
        for i, match in enumerate(headers):
            timestamp_str = match.group(1)
            metrics_str = match.group(2) or ""
            d = extract_date(timestamp_str)
            if d and d < min_date:
                continue

            # Text is between this header and the next
            start = match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
            content = body[start:end].strip()

            if not content:
                continue

            # Skip retweets
            if content.startswith("RT @"):
                continue

            # Determine type
            entry_type = "reply" if content.startswith("@") else "tweet"

            # Parse metrics
            metadata = {}
            if metrics_str:
                likes = re.search(r'♥(\d+)', metrics_str)
                rts = re.search(r'🔄(\d+)', metrics_str)
                if likes:
                    metadata["likes"] = int(likes.group(1))
                if rts:
                    metadata["retweets"] = int(rts.group(1))

            entries.append({
                "text": clean_text(content),
                "source": "twitter",
                "date": str(d) if d else "",
                "type": entry_type,
                "metadata": metadata
            })

    return entries


# ---------------------------------------------------------------------------
# Reddit Posts (from Posts/Reddit/ subreddit files)
# ---------------------------------------------------------------------------

def parse_reddit_posts(vault_path, min_date):
    """Parse Reddit subreddit comment files."""
    entries = []
    reddit_dir = vault_path / "Posts" / "Reddit"
    if not reddit_dir.exists():
        return entries

    for fpath in sorted(reddit_dir.glob("*.md")):
        if fpath.name == "_index.md":
            continue

        text = fpath.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        subreddit = fpath.stem

        # Format: ### YYYY-MM-DD\n text \n [link](...)
        # Some entries don't have dates, just text blocks
        date_header_pat = re.compile(r'^###\s+(\d{4}-\d{2}-\d{2})', re.MULTILINE)
        headers = list(date_header_pat.finditer(body))

        if headers:
            for i, match in enumerate(headers):
                d = extract_date(match.group(1))
                if d and d < min_date:
                    continue

                start = match.end()
                end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
                content = body[start:end].strip()

                # Remove trailing [link](...) lines
                content = re.sub(r'\[link\]\([^)]*\)\s*$', '', content).strip()

                # Skip [removed] and [deleted by user]
                if content in ("[removed]", "[deleted by user]", "[deleted]", ""):
                    continue

                entries.append({
                    "text": clean_text(content),
                    "source": "reddit",
                    "date": str(d) if d else "",
                    "type": "comment",
                    "metadata": {"subreddit": subreddit}
                })

    return entries


# ---------------------------------------------------------------------------
# Reddit from Writing/ directory
# ---------------------------------------------------------------------------

def parse_reddit_writing(vault_path, min_date):
    """Parse Reddit Comments/Posts from Writing/ directory (no dates, include all)."""
    entries = []

    for subdir in ["Reddit Comments (chessebel)", "Reddit Posts (chessebel)"]:
        wdir = vault_path / "Writing" / subdir
        if not wdir.exists():
            continue

        for fpath in sorted(wdir.glob("*.md")):
            text = fpath.read_text(encoding="utf-8", errors="replace")
            _, body = parse_frontmatter(text)

            # Remove the title line (# Reddit Comments...)
            body = re.sub(r'^#\s+.*$', '', body, count=1, flags=re.MULTILINE).strip()

            entry_type = "comment" if "Comments" in subdir else "post"

            # Split into individual entries by double newlines
            blocks = re.split(r'\n{2,}', body)
            for block in blocks:
                block = block.strip()
                if not block:
                    continue
                if block in ("[removed]", "[deleted by user]", "[deleted]"):
                    continue
                # Remove link lines
                block = re.sub(r'\[link\]\([^)]*\)\s*$', '', block).strip()
                if not block:
                    continue

                entries.append({
                    "text": clean_text(block),
                    "source": "reddit",
                    "date": "",
                    "type": entry_type,
                    "metadata": {"account": "chessebel"}
                })

    return entries


# ---------------------------------------------------------------------------
# Signal Conversations
# ---------------------------------------------------------------------------

def parse_signal(vault_path, min_date):
    """Parse Signal conversations, extracting only Jess Coors messages."""
    entries = []
    signal_dir = vault_path / "Conversations" / "Signal"
    if not signal_dir.exists():
        return entries

    # Pattern: **Speaker Name** (timestamp)
    msg_pat = re.compile(
        r'^\*\*(.+?)\*\*\s+\((\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\s+UTC)?)\)',
        re.MULTILINE
    )

    for fpath in sorted(signal_dir.glob("*.md")):
        text = fpath.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        headers = list(msg_pat.finditer(body))
        for i, match in enumerate(headers):
            speaker = match.group(1).strip()
            timestamp = match.group(2).strip()

            if speaker not in JESS_NAMES:
                continue

            d = extract_date(timestamp)
            if d and d < min_date:
                continue

            start = match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
            content = body[start:end].strip()

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "signal",
                "date": str(d) if d else "",
                "type": "message",
                "metadata": {"conversation": fpath.stem}
            })

    return entries


# ---------------------------------------------------------------------------
# Claude Conversations
# ---------------------------------------------------------------------------

def parse_claude(vault_path, min_date):
    """Parse Claude conversations, extracting only User messages."""
    entries = []
    claude_dir = vault_path / "Conversations" / "Claude"
    if not claude_dir.exists():
        return entries

    # Pattern: **User:** or **Claude:**
    msg_pat = re.compile(r'^\*\*(User|Claude)\:\*\*', re.MULTILINE)

    for fpath in sorted(claude_dir.glob("*.md")):
        # Try to get date from filename
        file_date = None
        date_match = re.match(r'(\d{4}-\d{2}-\d{2})', fpath.stem)
        if date_match:
            file_date = extract_date(date_match.group(1))
            if file_date and file_date < min_date:
                continue

        text = fpath.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        headers = list(msg_pat.finditer(body))
        for i, match in enumerate(headers):
            role = match.group(1)
            if role != "User":
                continue

            start = match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
            content = body[start:end].strip()

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "claude",
                "date": str(file_date) if file_date else "",
                "type": "message",
                "metadata": {"conversation": fpath.stem}
            })

    return entries


# ---------------------------------------------------------------------------
# ChatGPT Conversations
# ---------------------------------------------------------------------------

def parse_chatgpt(vault_path, min_date):
    """Parse ChatGPT conversations, extracting only User messages."""
    entries = []
    chatgpt_dir = vault_path / "Conversations" / "ChatGPT"
    if not chatgpt_dir.exists():
        return entries

    # Pattern: **User:** or **ChatGPT:**
    msg_pat = re.compile(r'^\*\*(User|ChatGPT)\:\*\*', re.MULTILINE)

    for fpath in sorted(chatgpt_dir.glob("*.md")):
        file_date = None
        date_match = re.match(r'(\d{4}-\d{2}-\d{2})', fpath.stem)
        if date_match:
            file_date = extract_date(date_match.group(1))
            if file_date and file_date < min_date:
                continue

        text = fpath.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        headers = list(msg_pat.finditer(body))
        for i, match in enumerate(headers):
            role = match.group(1)
            if role != "User":
                continue

            start = match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
            content = body[start:end].strip()

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "chatgpt",
                "date": str(file_date) if file_date else "",
                "type": "message",
                "metadata": {"conversation": fpath.stem}
            })

    return entries


# ---------------------------------------------------------------------------
# Gemini Conversations
# ---------------------------------------------------------------------------

def parse_gemini(vault_path, min_date):
    """Parse Gemini conversations. Format uses timestamped blocks, no speaker labels.
    Since these are single-user conversations with an AI, extract all non-AI content."""
    entries = []
    gemini_dir = vault_path / "Conversations" / "Gemini"
    if not gemini_dir.exists():
        return entries

    # Gemini format seems to vary; check for User/Gemini pattern or timestamp-only
    msg_pat = re.compile(r'^\*\*(User|Gemini)\:\*\*', re.MULTILINE)
    timestamp_pat = re.compile(r'^\*\*\[([^\]]+)\]\*\*', re.MULTILINE)

    for fpath in sorted(gemini_dir.glob("*.md")):
        file_date = None
        date_match = re.match(r'(\d{4}-\d{2}-\d{2})', fpath.stem)
        if date_match:
            file_date = extract_date(date_match.group(1))
            if file_date and file_date < min_date:
                continue

        text = fpath.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)

        # Try User/Gemini pattern first
        headers = list(msg_pat.finditer(body))
        if headers:
            for i, match in enumerate(headers):
                role = match.group(1)
                if role != "User":
                    continue
                start = match.end()
                end = headers[i + 1].start() if i + 1 < len(headers) else len(body)
                content = body[start:end].strip()
                if not content:
                    continue
                entries.append({
                    "text": clean_text(content),
                    "source": "gemini",
                    "date": str(file_date) if file_date else "",
                    "type": "message",
                    "metadata": {"conversation": fpath.stem}
                })
        else:
            # Timestamp-only format: all entries are user messages (single-message convos)
            ts_headers = list(timestamp_pat.finditer(body))
            if ts_headers:
                for i, match in enumerate(ts_headers):
                    start = match.end()
                    end = ts_headers[i + 1].start() if i + 1 < len(ts_headers) else len(body)
                    content = body[start:end].strip()
                    if not content:
                        continue
                    entries.append({
                        "text": clean_text(content),
                        "source": "gemini",
                        "date": str(file_date) if file_date else "",
                        "type": "message",
                        "metadata": {"conversation": fpath.stem}
                    })

    return entries


# ---------------------------------------------------------------------------
# Twitter DMs
# ---------------------------------------------------------------------------

def parse_twitter_dms(vault_path, min_date):
    """Parse Twitter DMs, extracting only Jess's messages (by user ID)."""
    entries = []
    dm_dir = vault_path / "Conversations" / "Twitter"
    if not dm_dir.exists():
        return entries

    # Format: **[timestamp] user_id:** message
    msg_pat = re.compile(
        r'^\*\*\[([^\]]+)\]\s+(\d+):\*\*\s*(.*)',
        re.MULTILINE
    )

    for fpath in sorted(dm_dir.glob("*.md")):
        text = fpath.read_text(encoding="utf-8", errors="replace")

        for match in msg_pat.finditer(text):
            timestamp = match.group(1)
            user_id = match.group(2)
            content = match.group(3).strip()

            if user_id != JESS_TWITTER_ID:
                continue

            # Parse date from timestamp like 2025-10-29T02:13:27
            d = None
            ts_match = re.match(r'(\d{4}-\d{2}-\d{2})', timestamp)
            if ts_match:
                d = extract_date(ts_match.group(1))
                if d and d < min_date:
                    continue

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "twitter_dm",
                "date": str(d) if d else "",
                "type": "message",
                "metadata": {}
            })

    return entries


# ---------------------------------------------------------------------------
# Texts (SMS)
# ---------------------------------------------------------------------------

def parse_texts(vault_path, min_date):
    """Parse SMS/Texts, extracting only (Sent) messages."""
    entries = []
    texts_dir = vault_path / "Conversations" / "Texts"
    if not texts_dir.exists():
        return entries

    # Format: **[YYYY-MM-DD HH:MM]** (Sent) message
    msg_pat = re.compile(
        r'^\*\*\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\]\*\*\s+\((\w+)\)\s+(.*)',
        re.MULTILINE
    )

    for fpath in sorted(texts_dir.glob("*.md")):
        text = fpath.read_text(encoding="utf-8", errors="replace")

        for match in msg_pat.finditer(text):
            timestamp = match.group(1)
            direction = match.group(2)
            content = match.group(3).strip()

            if direction != "Sent":
                continue

            d = extract_date(timestamp)
            if d and d < min_date:
                continue

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "texts",
                "date": str(d) if d else "",
                "type": "message",
                "metadata": {"contact": fpath.stem}
            })

    return entries


# ---------------------------------------------------------------------------
# Google Voice
# ---------------------------------------------------------------------------

def parse_google_voice(vault_path, min_date):
    """Parse Google Voice conversations, extracting only 'Me:' messages."""
    entries = []
    gv_dir = vault_path / "Conversations" / "Google Voice"
    if not gv_dir.exists():
        return entries

    # Format: **YYYY-MM-DD HH:MM** - Me: message
    # or: **YYYY-MM-DD HH:MM** - ContactName: message
    msg_pat = re.compile(
        r'^\*\*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\*\*\s+-\s+(\w+):\s+(.*)',
        re.MULTILINE
    )

    for fpath in sorted(gv_dir.glob("*.md")):
        text = fpath.read_text(encoding="utf-8", errors="replace")

        for match in msg_pat.finditer(text):
            timestamp = match.group(1)
            speaker = match.group(2)
            content = match.group(3).strip()

            if speaker != "Me":
                continue

            d = extract_date(timestamp)
            if d and d < min_date:
                continue

            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "google_voice",
                "date": str(d) if d else "",
                "type": "message",
                "metadata": {"contact": fpath.stem}
            })

    return entries


# ---------------------------------------------------------------------------
# Writing (Journal, Poetry, Prose, Keep, and others)
# ---------------------------------------------------------------------------

def parse_writing(vault_path, min_date):
    """Parse writing files: Journal, Poetry, Prose, Keep, and other writing dirs.
    These are entirely her text."""
    entries = []

    # Directories to include, with their type mapping
    writing_dirs = {
        "Journal": "journal",
        "Poetry": "poem",
        "Prose": "prose",
        "Keep": "note",
        "Debate LD": "prose",
        "Silverspell": "prose",
        "@jadzia_fax": "prose",
        "@SYNESTHEIZURE": "prose",
    }

    writing_base = vault_path / "Writing"
    if not writing_base.exists():
        return entries

    for subdir, entry_type in writing_dirs.items():
        dirpath = writing_base / subdir
        if not dirpath.exists():
            continue

        for fpath in sorted(dirpath.glob("**/*.md")):
            text = fpath.read_text(encoding="utf-8", errors="replace")
            fm, body = parse_frontmatter(text)

            # Try to get date from frontmatter or filename
            file_date = None
            if "created" in fm:
                file_date = extract_date(fm["created"])
            if not file_date:
                date_match = re.match(r'(\d{4}-\d{2}-\d{2})', fpath.stem)
                if date_match:
                    file_date = extract_date(date_match.group(1))

            # For undated writing, include it (we can't filter by date)
            if file_date and file_date < min_date:
                continue

            # Remove the title line (# Title)
            body = re.sub(r'^#\s+.*$', '', body, count=1, flags=re.MULTILINE).strip()

            # Remove metadata lines at top (like **Count:** etc)
            body = re.sub(r'^\*\*\w+:\*\*.*$', '', body, flags=re.MULTILINE).strip()
            body = re.sub(r'^---\s*$', '', body, flags=re.MULTILINE).strip()

            if not body:
                continue

            entries.append({
                "text": clean_text(body),
                "source": "writing",
                "date": str(file_date) if file_date else "",
                "type": entry_type,
                "metadata": {"file": fpath.name, "category": subdir}
            })

    return entries


# ---------------------------------------------------------------------------
# Writing extracts (Twitter DMs user messages, Claude/ChatGPT/Gemini user inputs)
# ---------------------------------------------------------------------------

def parse_writing_extracts(vault_path, min_date):
    """Parse pre-extracted user messages from Writing/ directory."""
    entries = []

    extract_dirs = {
        "Twitter DMs (user messages)": ("twitter_dm", "message"),
        "Claude Conversation": ("claude", "message"),
        "ChatGPT Conversation": ("chatgpt", "message"),
        "Gemini Conversations (user inputs)": ("gemini", "message"),
    }

    writing_base = vault_path / "Writing"

    for subdir, (source, entry_type) in extract_dirs.items():
        dirpath = writing_base / subdir
        if not dirpath.exists():
            continue

        for fpath in sorted(dirpath.glob("*.md")):
            text = fpath.read_text(encoding="utf-8", errors="replace")
            fm, body = parse_frontmatter(text)

            # Remove title
            body = re.sub(r'^#\s+.*$', '', body, count=1, flags=re.MULTILINE).strip()

            if not body:
                continue

            # These are concatenated user messages; split by double newlines
            # For Gemini, entries are separated by timestamps in brackets
            if source == "gemini":
                # Split by timestamp pattern: [Mon DD, YYYY, HH:MM:SS AM/PM MST]
                ts_pat = re.compile(r'^\[([^\]]+)\]\s*$', re.MULTILINE)
                parts = ts_pat.split(body)
                # parts alternates: text, timestamp, text, timestamp...
                for k in range(0, len(parts)):
                    block = parts[k].strip()
                    if not block:
                        continue
                    # Skip if it looks like a timestamp
                    if re.match(r'^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d', block):
                        continue
                    # Skip image references
                    if block.startswith("- ") and block.endswith(".png"):
                        continue
                    if block == "---":
                        continue

                    entries.append({
                        "text": clean_text(block),
                        "source": source + "_writing",
                        "date": "",
                        "type": entry_type,
                        "metadata": {"file": fpath.name}
                    })
            else:
                # Split by double newlines for other sources
                blocks = re.split(r'\n{2,}', body)
                for block in blocks:
                    block = block.strip()
                    if not block or block == "---":
                        continue
                    entries.append({
                        "text": clean_text(block),
                        "source": source + "_writing",
                        "date": "",
                        "type": entry_type,
                        "metadata": {"file": fpath.name}
                    })

    return entries


# ---------------------------------------------------------------------------
# Discord (skip unless speaker labels present)
# ---------------------------------------------------------------------------

def parse_discord(vault_path, min_date):
    """Parse Discord conversations. Only extract if speaker labels identify Jess."""
    entries = []
    discord_dir = vault_path / "Conversations" / "Discord"
    if not discord_dir.exists():
        return entries

    # Check for speaker-labeled format: **Speaker:** or **[timestamp] Speaker:**
    # The format we saw was: **[timestamp]** message (no speaker labels in DMs)
    # So we skip these per instructions unless we find labeled ones

    jess_pat = re.compile(
        r'^\*\*(?:\[[^\]]*\]\s+)?(?:Jess Coors|jess|jessh|synestheizure|jadzia_fax)\s*(?::|)\*\*\s*(.*)',
        re.MULTILINE | re.IGNORECASE
    )

    for fpath in sorted(discord_dir.glob("*.md")):
        text = fpath.read_text(encoding="utf-8", errors="replace")

        # Only process if there are speaker labels (contains :** pattern beyond frontmatter)
        # Quick check: does the body contain any bolded speaker name?
        _, body = parse_frontmatter(text)

        for match in jess_pat.finditer(body):
            content = match.group(1).strip()
            if not content:
                continue

            entries.append({
                "text": clean_text(content),
                "source": "discord",
                "date": "",
                "type": "message",
                "metadata": {"file": fpath.name}
            })

    return entries


# ---------------------------------------------------------------------------
# Filtering and deduplication
# ---------------------------------------------------------------------------

def filter_entries(entries, min_chars=10):
    """Filter out short messages, URL-only content, and duplicates."""
    seen = set()
    filtered = []

    for entry in entries:
        text = entry["text"]

        # Skip very short
        if len(text) < min_chars:
            continue

        # Skip URL-only
        if is_just_url(text):
            continue

        # Skip [removed] / [deleted]
        if text in ("[removed]", "[deleted by user]", "[deleted]"):
            continue

        # Deduplicate
        if text in seen:
            continue
        seen.add(text)

        filtered.append(entry)

    return filtered


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def compute_stats(entries):
    """Compute and print statistics."""
    by_source = defaultdict(list)
    for e in entries:
        by_source[e["source"]].append(e)

    print("\n" + "=" * 70)
    print("EXTRACTION STATISTICS")
    print("=" * 70)

    total_examples = 0
    total_words = 0

    for source in sorted(by_source.keys()):
        items = by_source[source]
        words = sum(len(e["text"].split()) for e in items)
        dates = [e["date"] for e in items if e["date"]]

        min_d = min(dates) if dates else "n/a"
        max_d = max(dates) if dates else "n/a"

        # Find shortest and longest
        shortest = min(items, key=lambda e: len(e["text"]))
        longest = max(items, key=lambda e: len(e["text"]))

        print(f"\n--- {source} ---")
        print(f"  Examples: {len(items):,}")
        print(f"  Words:    {words:,}")
        print(f"  Date range: {min_d} to {max_d}")
        short_preview = shortest['text'][:80].encode('ascii', 'replace').decode('ascii')
        long_preview = longest['text'][:80].encode('ascii', 'replace').decode('ascii')
        print(f"  Shortest ({len(shortest['text'])} chars): {short_preview}...")
        print(f"  Longest  ({len(longest['text'])} chars): {long_preview}...")

        total_examples += len(items)
        total_words += words

    print(f"\n{'=' * 70}")
    print(f"TOTAL: {total_examples:,} examples, {total_words:,} words")
    print(f"Estimated tokens: ~{int(total_words / 0.75):,}")
    print(f"{'=' * 70}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract Jess's text from personal archive for LM fine-tuning."
    )
    parser.add_argument(
        "--vault", type=str,
        default=r"C:\Users\Jessh\Documents\data-vault",
        help="Path to data vault"
    )
    parser.add_argument(
        "--output", type=str,
        default=r"C:\Users\Jessh\Documents\latent-space-sculpting\data\training_data.jsonl",
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--min-date", type=str, default="2024-01-01",
        help="Minimum date to include (YYYY-MM-DD). Default: 2024-01-01"
    )
    parser.add_argument(
        "--min-chars", type=int, default=10,
        help="Minimum character count to include. Default: 10"
    )
    parser.add_argument(
        "--include-undated", action="store_true", default=True,
        help="Include entries without dates (default: True)"
    )
    parser.add_argument(
        "--no-include-undated", action="store_false", dest="include_undated",
        help="Exclude entries without parseable dates"
    )

    args = parser.parse_args()
    vault_path = Path(args.vault)
    output_path = Path(args.output)
    min_date = date.fromisoformat(args.min_date)

    if not vault_path.exists():
        print(f"ERROR: Vault path does not exist: {vault_path}", file=sys.stderr)
        sys.exit(1)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Vault:    {vault_path}")
    print(f"Output:   {output_path}")
    print(f"Min date: {min_date}")
    print(f"Min chars: {args.min_chars}")
    print()

    # Run all parsers
    all_entries = []

    parsers = [
        ("Twitter posts", parse_twitter_posts),
        ("Reddit posts", parse_reddit_posts),
        ("Reddit writing", parse_reddit_writing),
        ("Signal", parse_signal),
        ("Claude conversations", parse_claude),
        ("ChatGPT conversations", parse_chatgpt),
        ("Gemini conversations", parse_gemini),
        ("Twitter DMs", parse_twitter_dms),
        ("Texts/SMS", parse_texts),
        ("Google Voice", parse_google_voice),
        ("Writing", parse_writing),
        ("Writing extracts", parse_writing_extracts),
        ("Discord", parse_discord),
    ]

    for name, parser_fn in parsers:
        print(f"Parsing {name}...", end=" ", flush=True)
        try:
            entries = parser_fn(vault_path, min_date)
            print(f"{len(entries):,} raw entries")
            all_entries.extend(entries)
        except Exception as e:
            print(f"ERROR: {e}")

    # Filter
    if not args.include_undated:
        all_entries = [e for e in all_entries if e["date"]]

    print(f"\nTotal raw entries: {len(all_entries):,}")
    filtered = filter_entries(all_entries, min_chars=args.min_chars)
    print(f"After filtering:   {len(filtered):,}")

    # Stats
    compute_stats(filtered)

    # Write JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in filtered:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Written to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
