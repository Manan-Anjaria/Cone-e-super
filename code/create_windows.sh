#!/bin/bash

# Check if tmux is installed
if command -v tmux &> /dev/null; then
    # Create a new tmux session called "robot" and window 1
    tmux new-session -d -s robot -n window1

    # Enable mouse mode
    tmux set -g mouse on

    # Split the window into three equal vertical panes
    tmux split-window -h -t robot:0           # Now: 0.0 (left), 0.1 (right)
    tmux split-window -h -t robot:0.0         # Now: 0.0 (left), 0.2 (middle), 0.1 (right)

    # Even out the panes
    tmux select-layout -t robot:0 even-horizontal

    # Send commands to each pane
    tmux send-keys -t robot:0.0 'mamba activate robot && cd robot/extra' C-m
    tmux send-keys -t robot:0.1 'mamba activate robot && cd robot/robot' C-m
    tmux send-keys -t robot:0.2 'mamba activate robot && cd robot/robot/teleop' C-m

    # Attach to the session
    tmux attach-session -t robot
fi