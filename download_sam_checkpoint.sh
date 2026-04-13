#!/usr/bin/env bash
set -e

mkdir -p checkpoints/SAM
echo "Please download the official SAM checkpoint manually and place it here:"
echo "  checkpoints/SAM/sam_vit_h_4b8939.pth"
echo
echo "Why manual?"
echo "- Checkpoint files are large."
echo "- They should not be committed into GitHub."
echo "- This repo already reserves the correct folder path."
