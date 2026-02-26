#!/usr/bin/env python3
"""
Simple grep replacement using Python
Usage: python rg.py "pattern" [path] [--include=.py]
"""
import os
import sys
import re
import argparse

def grep(pattern, path, include=None, context=0):
    """Search for pattern in files"""
    results = []
    
    for root, dirs, files in os.walk(path):
        # Skip hidden directories and common exclusions
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules']]
        
        for file in files:
            # Filter by extension if specified
            if include and not any(file.endswith(ext.replace('.', '')) for ext in include.split(',')):
                continue
            
            filepath = os.path.join(root, file)
            
            try:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    for lineno, line in enumerate(f, 1):
                        if re.search(pattern, line, re.IGNORECASE):
                            results.append({
                                'file': filepath,
                                'line': lineno,
                                'content': line.rstrip()
                            })
            except Exception as e:
                pass
    
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Simple grep replacement')
    parser.add_argument('pattern', help='Search pattern')
    parser.add_argument('path', nargs='?', default='.', help='Path to search')
    parser.add_argument('--include', help='File extensions (e.g., .py,.js)')
    parser.add_argument('-n', '--line-number', action='store_true', help='Show line numbers')
    parser.add_argument('-C', '--context', type=int, default=0, help='Context lines')
    
    args = parser.parse_args()
    
    results = grep(args.pattern, args.path, args.include)
    
    for r in results:
        rel_path = os.path.relpath(r['file'], args.path) if args.path != '.' else r['file']
        if args.line_number:
            print(f"{rel_path}:{r['line']}: {r['content']}")
        else:
            print(f"{rel_path}: {r['content']}")
    
    print(f"\nFound {len(results)} matches")
