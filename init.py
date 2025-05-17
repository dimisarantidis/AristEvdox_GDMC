#!/usr/bin/env python3



# Script to overwrite an older save to minecraft save folder
# src1 = "C:/Users/dimis/Documents/AI-Thesis/06 MC Saves/Empty World"
# dest1 ="C:/Games/UltimMC/instances/1.20.2/.minecraft/saves/Empty World"
import sys
import os
import shutil # to copy/paste files (optional for development)


# Overwrite Folder
def copyDirTree(root_src_dir,root_dst_dir):
    """
    Copy directory tree. Overwrites also read only files.
    :param root_src_dir: source directory
    :param root_dst_dir:  destination directory
    """
    for src_dir, dirs, files in os.walk(root_src_dir):
        dst_dir = src_dir.replace(root_src_dir, root_dst_dir, 1)
        if not os.path.exists(dst_dir):
            os.makedirs(dst_dir)
        for file_ in files:
            src_file = os.path.join(src_dir, file_)
            dst_file = os.path.join(dst_dir, file_)
            if os.path.exists(dst_file):
                try:
                    os.remove(dst_file)
                except PermissionError as exc:
                    os.chmod(dst_file, os.stat.S_IWUSR)
                    os.remove(dst_file)
            shutil.copy(src_file, dst_dir)
    return 0

# Initialize a world to an empty one from saved. WARNING: COMMENT THESE LINES TO KEEP CHANGES ON THE MAP
projectPath = "C:/Users/dimis/Documents/AI-Thesis"
src1 = "C:/Users/dimis/Documents/AI-Thesis/06 MC Saves/Empty World"
dest1 ="C:/Games/UltimMC/instances/1.20.2/.minecraft/saves/Empty World"
print("Reverting to Default Save: Empty World. Any progress has been overwriten.")
copyDirTree(src1,dest1)

src2 = "C:/Users/dimis/Documents/AI-Thesis/06 MC Saves/My World 01"
dest2 ="C:/Games/UltimMC/instances/1.20.2/.minecraft/saves/My World 01"
print("Reverting to Default Save: My World 01. Any progress has been overwriten.")
copyDirTree(src2,dest2)

# Ideally I would like at this point to directly open that save/world, but I encountered problems with the mods and the minecraft launcher when trying to load into the world from the terminal

#cd "C:\Games\UltimMC\" UltimMC.exe -l "1.20.2" -w "Empty World"
#-s "http://localhost:9000/" -a MillenialBloomer 