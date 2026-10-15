#!/usr/bin/env python3

#---------- README START ----------
# Dear reader, welcome to
# AristEvdox PcG
# a Minecraft Settlement Procedural Generator.

#Copyrights, Author Trivia, Requirements, Algorithm Short Description and Notes. Code starts from line 53.

# Copyright © Dimitrios G. Sarantidis 2026.
# This work is licensed under a Creative Commons Attribution 4.0 International License.
# The author has no conflict of interest to disclose regarding the research and publication of this research project.

# This Procedural Generator (PcG) was developed to compete in the international Generative Design in Minecraft Competition (GDMC) for 2026.
# This project also served as a basis for the author's Thesis for the Computer Science Master (MScCS) of 
# the Electrical and Computer Engineering (ECE) Department of the National Technical University of Athens (NTUA) in Greece.
# The generator was named after two greek female mythological figures, which also happen to be the two grandmothers of the author,
# Arestea, meaning "Excellence" and
# Evdoxea, meaning "Good Fame/Good Judgement/Glory",
# the contribution of whom (and their family lines) resulted in the survival and prosperity of the author,
# which in turn enabled this work.

# Requirements:
# CPU: Intel Core i3-3210, AMD A8-7600 APU, Apple M1 chip, or equivalent.
# MEMORY: 4 GB or more.
# STORAGE: 1 GB (SSD not required) or more.
# OS: Windows 7/macOS mojave or any modern Linux 64-bit distro from 2014 onward.
# JDKs: Java 17, Python 3.12.
# Minecraft Java Version 1.20.2.
# Minecraft Mods: Forge Mod Version 48.0, GDPC Mod Version 6.0.

# How to run this script:
# 0) Provided all requirements are met
# 1) Open Minecraft with the required mods and version
# 2) Enter a world (save) that you want to apply the generator, where cheats must be enabled (in advanced options)
# 3) Once ingame, open chat by pressing "T"
# 4) Designate a build area via the command "/setbuildarea ..." and press enter
#       for example: /setbuildarea ~-50 ~-50 ~-50 ~51 ~51 ~51 (tilde means from current player position)
#       meaning set an area to build from the player's position starting point P1 to player's position ending point P2
#       where P1 = (x=player.x-50, y=player.y-50, z=player.z-50) and P2 = (x=player.x+51, y=player.y+51, z=player.z+51) and
#       x is length with positives towards east, y is height with positives towards up and z is width with positives towards south
# 5) Open terminal in an other window and run this script.
#       example: python filename.py
#
# ALTERNATIVELY to step 4, you can skip /setbuildarea entirely and hand the
# location straight to the script as command-line coordinates:
#       python filename.py --x1 -80 --y1 62 --z1 248 --x2 -34 --y2 80 --z2 290
# This builds the exact box from (-80, 62, 248) to (-34, 80, 290) regardless
# of what (if anything) is set in-game. Add --seed N for a reproducible
# settlement layout (same terrain -> same boundary shape and plot layout).

# Thank you for taking the time read all of this, you are awesome. I hope you to find my work helpfull.
# ---------- README FINISH ----------

# ---------- CODE START ----------
from __future__ import annotations

import sys
import math
import random
import heapq
import time
import importlib
import pkgutil

from dataclasses import dataclass
from typing import Optional, List, Set, Tuple, Dict

import numpy as np

from scipy.ndimage import (
    gaussian_filter,
    distance_transform_edt,
    gaussian_filter1d,      # Added for Y-profile smoothing
)

from gdpc import Editor, Block
from gdpc.vector_tools import Box, Rect, ivec2


# =============================================================================
# CONFIGURATION
# =============================================================================

SEA_LEVEL = 63
MIN_BUILDING_GROUND_Y = SEA_LEVEL + 1
TERRAIN_SMOOTH_SIGMA = 1.5
TERRAIN_MACRO_SIGMA = 8.0
TERRAIN_ROUGHNESS_SIGMA = 2.0
TERRAIN_CURVATURE_SIGMA = 2.0
MAX_BUILDING_SLOPE = 2.5
MAX_BUILDING_HEIGHT_RANGE_HOUSE = 5.0
MAX_BUILDING_HEIGHT_RANGE_APARTMENT = 4.0          # Will be overridden for apartments
MIN_BUILDING_COVERAGE_HOUSE = 0.72
MIN_BUILDING_COVERAGE_APARTMENT = 0.82             # Will be overridden for apartments
VALLEY_THRESHOLD = 2.5
RIDGE_THRESHOLD = 2.5
ROUGHNESS_SOFT_LIMIT = 2.5
ROUGHNESS_HARD_LIMIT = 5.0
STEEP_SLOPE_THRESHOLD = 4.0
WATER_DISTANCE_SCALE = 10.0

ROAD_BLOCK = Block("minecraft:black_concrete")
ROAD_NETWORK_CANDIDATES = 10
ROAD_BASE_WIDTH = 3
ROAD_SECONDARY_WIDTH = 3
ROAD_MAIN_WIDTH = 5
ROAD_CORE_WIDTH = 7
ROAD_BRANCH_PROBABILITY = 0.75
ROAD_CHILD_BRANCH_PROBABILITY = 0.42
ROAD_MIN_LENGTH = 10
ROAD_MAX_LENGTH = 80
ROAD_STEP = 3
ROAD_TERRAIN_SLOPE_PENALTY = 2.0
ROAD_ROUGHNESS_PENALTY = 1.2
ROAD_STEEP_PENALTY = 4.0
ROAD_DOMAIN_MARGIN = 1
ROAD_MAX_TERRAIN_SLOPE = 5.0

HOUSE_SIZE = 11
APARTMENT_SIZE = 27
HOUSE_ROAD_DISTANCE_MIN = 3.0
HOUSE_ROAD_DISTANCE_MAX = 18.0
APARTMENT_ROAD_DISTANCE_MIN = 4.0
APARTMENT_ROAD_DISTANCE_MAX = 24.0
MIN_DISTANCE_BETWEEN_HOUSES = 2
MIN_DISTANCE_BETWEEN_APARTMENTS = 3

GROWTH_CLUSTER_BONUS = 1.5
GROWTH_DISTANCE_DECAY = 0.02
GROWTH_RANDOMNESS = 0.15
GROWTH_MAX_BUILDINGS_EVAL = 80
GROWTH_MAX_BUILDINGS_FINAL = 200
GROWTH_APARTMENT_DENSITY_THRESHOLD = 3.0          # Will be multiplied by 0.7 in growth logic
MAX_APARTMENTS = 20

# ---------- APARTMENT FREQUENCY BOOST CONFIGURATIONS (NEW) ----------
APARTMENT_FREQUENCY_FACTOR = 1.5                  # Multiplier for apartment suitability
APARTMENT_MAX_SLOPE = 3.2                         # was effectively MAX_BUILDING_SLOPE (2.5)
APARTMENT_MAX_HEIGHT_RANGE = 6.0                  # was 4.0
APARTMENT_MIN_COVERAGE = 0.70                     # was 0.82
APARTMENT_MAX_WATER_RATIO = 0.25                  # was 0.18
APARTMENT_MAX_DIST_FROM_CENTER = 80               # was 50
# ---------------------------------------------------------------------

BUILDING_BATCH_SIZE = 200
DEFAULT_BUILDING_ORIENTATION = "north"

ENABLE_FOOTPATHS = True
FOOTPATH_BLOCK = Block("minecraft:dirt_path")
FOOTPATH_WIDTH = 1
FOOTPATH_MAX_LENGTH = 32

ENABLE_ROAD_LIGHTING = True
LIGHT_BLOCK = Block("minecraft:lantern", {"hanging": "false"})
LIGHT_SPACING = 9
LIGHT_MIN_ROAD_WIDTH = 3

ENABLE_RETAINING_WALLS = True
RETAINING_WALL_BLOCK = Block("minecraft:stone_bricks")
RETAINING_WALL_MAX_HEIGHT = 4
RETAINING_WALL_SLOPE_THRESHOLD = 2.75

ENABLE_ENVIRONMENTAL_STORYTELLING = True
RUIN_BLOCK = Block("minecraft:mossy_cobblestone")
RUIN_VARIANTS = (
    Block("minecraft:mossy_cobblestone"),
    Block("minecraft:stone_bricks"),
    Block("minecraft:cracked_stone_bricks"),
)
MAX_STORY_ELEMENTS = 12

GUARANTEE_AT_LEAST_ONE_BUILDING = True
EMERGENCY_MAX_TERRAIN_CUT = 12
EMERGENCY_ABSOLUTE_MAX_TERRAIN_CUT = 32
EMERGENCY_CLEARANCE_HEIGHT = 12
EMERGENCY_SEARCH_RADIUS = 80
EMERGENCY_MAX_ROAD_DISTANCE = 24.0
EMERGENCY_ROAD_BUFFER = 2
EMERGENCY_FILL_BLOCK = Block("minecraft:dirt")
EMERGENCY_SURFACE_BLOCK = Block("minecraft:grass_block")

VERBOSE = True


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TerrainAnalysis:
    elevation: np.ndarray
    smoothed: np.ndarray
    slope: np.ndarray
    roughness: np.ndarray
    relative_elevation: np.ndarray
    curvature: np.ndarray
    valley_score: np.ndarray
    ridge_score: np.ndarray
    water_distance: np.ndarray
    suitability: np.ndarray
    terrain_class: np.ndarray


@dataclass
class Plateau:
    x: int
    z: int
    width: int
    height: int
    mean_y: float
    area: int


@dataclass
class RoadNode:
    x: float
    z: float
    depth: int
    width: int


@dataclass
class RoadBranch:
    nodes: list[RoadNode]
    depth: int
    width: int


@dataclass
class BuildingSite:
    x: int
    z: int
    size: int
    ground_y: int
    coverage: float
    slope: float
    height_range: float
    shallow_water_cells: int
    terrain_class: str
    suitability: float


@dataclass
class BuildingCandidate:
    x: int
    z: int
    size: int
    ground_y: int
    orientation: str
    distance_to_road: float
    slope: float
    height_range: float
    shallow_water_cells: int
    score: float
    building_type: str = "house"
    terrain_class: str = "unknown"
    district: str = "residential"


@dataclass
class RoadNetworkEvaluation:
    branches: list[RoadBranch]
    road_cells: set[tuple[int, int]]
    houses: list[BuildingCandidate]
    apartments: list[BuildingCandidate]
    score: tuple


@dataclass
class RoadField:
    distance: np.ndarray
    nearest_x: np.ndarray
    nearest_z: np.ndarray
    nearest_width: np.ndarray


# =============================================================================
# GENERAL UTILITIES
# =============================================================================

def log(message: str) -> None:
    if VERBOSE:
        print(message)


def deterministic_cell_random(x: int, z: int, seed: int) -> float:
    value = ((x * 73856093) ^ (z * 19349663) ^ (seed * 83492791)) & 0xFFFFFFFF
    return value / 0x100000000


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def distance_2d(x1: float, z1: float, x2: float, z2: float) -> float:
    return math.hypot(x2 - x1, z2 - z1)


def local_to_global(buildArea: Box, x: int, z: int) -> tuple[int, int]:
    return (int(buildArea.offset.x) + x, int(buildArea.offset.z) + z)


def local_position_to_global(buildArea: Box, x: int, y: int, z: int) -> tuple[int, int, int]:
    gx, gz = local_to_global(buildArea, x, z)
    return (gx, y, gz)


# =============================================================================
# HEIGHTMAP & TERRAIN ANALYSIS
# =============================================================================

def get_heightmap(worldSlice) -> np.ndarray:
    try:
        heightmap = worldSlice.heightmaps["MOTION_BLOCKING_NO_LEAVES"]
    except KeyError:
        heightmap = worldSlice.heightmaps["MOTION_BLOCKING"]
    return np.asarray(heightmap, dtype=float)


def terrain_slope_map(heightmap: np.ndarray) -> np.ndarray:
    dz, dx = np.gradient(heightmap)
    return np.sqrt(dx * dx + dz * dz)


def smooth_heightmap(heightmap: np.ndarray) -> np.ndarray:
    return gaussian_filter(heightmap, sigma=TERRAIN_SMOOTH_SIGMA)


def calculate_roughness(heightmap: np.ndarray) -> np.ndarray:
    local_mean = gaussian_filter(heightmap, sigma=TERRAIN_ROUGHNESS_SIGMA)
    local_sq_mean = gaussian_filter(heightmap * heightmap, sigma=TERRAIN_ROUGHNESS_SIGMA)
    variance = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    return np.sqrt(variance)


def calculate_curvature(heightmap: np.ndarray) -> np.ndarray:
    smoothed = gaussian_filter(heightmap, sigma=TERRAIN_CURVATURE_SIGMA)
    dz, dx = np.gradient(smoothed)
    dzz, dzx = np.gradient(dz)
    dxz, dxx = np.gradient(dx)
    return dxx + dzz


def calculate_relative_elevation(heightmap: np.ndarray) -> np.ndarray:
    macro = gaussian_filter(heightmap, sigma=TERRAIN_MACRO_SIGMA)
    return heightmap - macro


def calculate_valley_score(relative_elevation: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    valley = np.maximum(-relative_elevation, 0.0)
    concavity = np.maximum(curvature, 0.0)
    return valley + concavity * 1.5


def calculate_ridge_score(relative_elevation: np.ndarray, curvature: np.ndarray) -> np.ndarray:
    ridge = np.maximum(relative_elevation, 0.0)
    convexity = np.maximum(-curvature, 0.0)
    return ridge + convexity * 1.5


def calculate_water_distance(heightmap: np.ndarray) -> np.ndarray:
    water_mask = heightmap <= SEA_LEVEL + 1
    if not np.any(water_mask):
        return np.full(heightmap.shape, 9999.0, dtype=float)
    return distance_transform_edt(~water_mask)


def normalize_feature(values: np.ndarray, percentile_low: float = 5.0, percentile_high: float = 95.0) -> np.ndarray:
    low = float(np.percentile(values, percentile_low))
    high = float(np.percentile(values, percentile_high))
    if high <= low:
        return np.zeros_like(values, dtype=float)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def classify_terrain(heightmap: np.ndarray, slope: np.ndarray, roughness: np.ndarray,
                     relative_elevation: np.ndarray, valley_score: np.ndarray,
                     ridge_score: np.ndarray, water_distance: np.ndarray) -> np.ndarray:
    classes = np.full(heightmap.shape, "plain", dtype=object)
    waterfront = water_distance <= WATER_DISTANCE_SCALE
    deep_water = heightmap < SEA_LEVEL
    steep = slope >= STEEP_SLOPE_THRESHOLD
    rugged = roughness >= ROUGHNESS_HARD_LIMIT
    valleys = valley_score >= VALLEY_THRESHOLD
    ridges = ridge_score >= RIDGE_THRESHOLD

    classes[deep_water] = "water"
    classes[(~deep_water) & waterfront] = "waterfront"
    classes[(~deep_water) & steep] = "steep_slope"
    classes[(~deep_water) & rugged] = "rugged"
    classes[(~deep_water) & (~steep) & (~rugged) & valleys] = "valley"
    classes[(~deep_water) & (~steep) & (~rugged) & (~valleys) & ridges] = "ridge"

    gentle_plateau = ((~deep_water) & (slope <= MAX_BUILDING_SLOPE) &
                      (roughness <= ROUGHNESS_SOFT_LIMIT) & (np.abs(relative_elevation) <= 3.0))
    classes[gentle_plateau] = "plateau"
    return classes


def calculate_terrain_suitability(heightmap: np.ndarray, slope: np.ndarray, roughness: np.ndarray,
                                  relative_elevation: np.ndarray, water_distance: np.ndarray,
                                  terrain_class: np.ndarray) -> np.ndarray:
    slope_score = 1.0 - np.clip(slope / (MAX_BUILDING_SLOPE * 1.5), 0.0, 1.0)
    roughness_score = 1.0 - np.clip(roughness / ROUGHNESS_HARD_LIMIT, 0.0, 1.0)
    water_score = np.clip(water_distance / WATER_DISTANCE_SCALE, 0.0, 1.0)
    suitability = slope_score * 0.40 + roughness_score * 0.25 + water_score * 0.20
    suitability[terrain_class == "water"] = 0.0
    suitability[terrain_class == "steep_slope"] *= 0.35
    suitability[terrain_class == "rugged"] *= 0.45
    suitability[terrain_class == "valley"] *= 1.15
    suitability[terrain_class == "plateau"] *= 1.20
    suitability[terrain_class == "waterfront"] *= 0.90
    return np.clip(suitability, 0.0, 1.0)


def analyze_terrain(heightmap: np.ndarray) -> TerrainAnalysis:
    smoothed = smooth_heightmap(heightmap)
    slope = terrain_slope_map(heightmap)
    roughness = calculate_roughness(heightmap)
    relative_elevation = calculate_relative_elevation(heightmap)
    curvature = calculate_curvature(heightmap)
    valley_score = calculate_valley_score(relative_elevation, curvature)
    ridge_score = calculate_ridge_score(relative_elevation, curvature)
    water_distance = calculate_water_distance(heightmap)
    terrain_class = classify_terrain(heightmap, slope, roughness, relative_elevation,
                                     valley_score, ridge_score, water_distance)
    suitability = calculate_terrain_suitability(heightmap, slope, roughness, relative_elevation,
                                                water_distance, terrain_class)
    return TerrainAnalysis(
        elevation=heightmap, smoothed=smoothed, slope=slope, roughness=roughness,
        relative_elevation=relative_elevation, curvature=curvature,
        valley_score=valley_score, ridge_score=ridge_score,
        water_distance=water_distance, suitability=suitability, terrain_class=terrain_class
    )


# =============================================================================
# PLATEAUS, DOMAIN, CITY CENTER
# =============================================================================

def find_plateaus(heightmap: np.ndarray, max_slope: float = MAX_BUILDING_SLOPE) -> list[Plateau]:
    slope = terrain_slope_map(heightmap)
    mask = slope <= max_slope
    visited = np.zeros(mask.shape, dtype=bool)
    h, w = mask.shape
    plateaus = []
    for x in range(h):
        for z in range(w):
            if not mask[x, z] or visited[x, z]:
                continue
            queue = [(x, z)]
            visited[x, z] = True
            cells = []
            while queue:
                cx, cz = queue.pop()
                cells.append((cx, cz))
                for nx, nz in ((cx-1, cz), (cx+1, cz), (cx, cz-1), (cx, cz+1)):
                    if 0 <= nx < h and 0 <= nz < w and not visited[nx, nz] and mask[nx, nz]:
                        visited[nx, nz] = True
                        queue.append((nx, nz))
            if len(cells) < HOUSE_SIZE * HOUSE_SIZE:
                continue
            xs = [c[0] for c in cells]
            zs = [c[1] for c in cells]
            plateaus.append(Plateau(
                x=min(xs), z=min(zs),
                width=max(xs)-min(xs)+1, height=max(zs)-min(zs)+1,
                mean_y=float(np.mean([heightmap[cx, cz] for cx, cz in cells])),
                area=len(cells)
            ))
    return plateaus


def build_settlement_domain(terrain: TerrainAnalysis) -> np.ndarray:
    heightmap = terrain.elevation
    domain = np.ones_like(heightmap, dtype=bool)
    domain &= terrain.slope <= ROAD_MAX_TERRAIN_SLOPE
    domain &= heightmap >= SEA_LEVEL
    domain &= terrain.roughness <= ROUGHNESS_HARD_LIMIT * 1.5
    domain[terrain.terrain_class == "water"] = False
    return domain


def determine_terrain_level(heightmap: np.ndarray) -> int:
    valid = heightmap[heightmap >= SEA_LEVEL]
    if valid.size == 0:
        return MIN_BUILDING_GROUND_Y
    return max(MIN_BUILDING_GROUND_Y, int(round(float(np.median(valid)))) - 1)


def choose_city_center(terrain: TerrainAnalysis, domain: np.ndarray) -> tuple[int, int]:
    ys, xs = np.where(domain)
    if len(ys) == 0:
        return (terrain.elevation.shape[0] // 2, terrain.elevation.shape[1] // 2)
    suitability = terrain.suitability[ys, xs]
    valley = normalize_feature(terrain.valley_score[ys, xs])
    plateau = (terrain.terrain_class[ys, xs] == "plateau").astype(float)
    center_x = float(np.mean(ys))
    center_z = float(np.mean(xs))
    distance = np.sqrt((ys - center_x)**2 + (xs - center_z)**2)
    max_dist = float(np.max(distance)) if len(distance) else 1.0
    centrality = 1.0 - distance / max(max_dist, 1.0)
    score = suitability * 0.35 + valley * 0.25 + plateau * 0.25 + centrality * 0.15
    idx = int(np.argmax(score))
    return (int(ys[idx]), int(xs[idx]))


# =============================================================================
# BUILDING SITES (MODIFIED with relaxed apartment thresholds)
# =============================================================================

def count_water_exposed_cells(heightmap: np.ndarray, x: int, z: int, size: int) -> int:
    half = size // 2
    min_x = max(0, x - half)
    max_x = min(heightmap.shape[0], x + half + 1)
    min_z = max(0, z - half)
    max_z = min(heightmap.shape[1], z + half + 1)
    patch = heightmap[min_x:max_x, min_z:max_z]
    return int(np.count_nonzero(patch <= SEA_LEVEL + 1))


def footprint_statistics(heightmap: np.ndarray, x: int, z: int, size: int) -> tuple[float, float, float]:
    half = size // 2
    min_x = x - half; max_x = x + half + 1
    min_z = z - half; max_z = z + half + 1
    if min_x < 0 or min_z < 0 or max_x > heightmap.shape[0] or max_z > heightmap.shape[1]:
        return (0.0, float("inf"), float("inf"))
    patch = heightmap[min_x:max_x, min_z:max_z]
    return (float(np.median(patch)), float(np.mean(terrain_slope_map(patch))), float(np.ptp(patch)))


def generate_building_sites(terrain: TerrainAnalysis, heightmap_override: Optional[np.ndarray] = None) -> tuple[list[BuildingSite], list[BuildingSite]]:
    """
    Generate building sites using an optional heightmap override (for road flattening).
    Apartments use relaxed thresholds defined in config to increase their frequency.
    """
    heightmap = heightmap_override if heightmap_override is not None else terrain.elevation
    h, w = heightmap.shape
    house_sites = []
    apartment_sites = []

    # Houses (strict)
    half = HOUSE_SIZE // 2
    for x in range(half, h - half):
        for z in range(half, w - half):
            patch = heightmap[x-half:x+half+1, z-half:z+half+1]
            patch_slope = terrain.slope[x-half:x+half+1, z-half:z+half+1]
            height_range = float(np.ptp(patch))
            mean_slope = float(np.mean(patch_slope))
            coverage = float(np.mean(patch >= MIN_BUILDING_GROUND_Y))
            shallow_water = count_water_exposed_cells(heightmap, x, z, HOUSE_SIZE)
            if (coverage < MIN_BUILDING_COVERAGE_HOUSE or height_range > MAX_BUILDING_HEIGHT_RANGE_HOUSE or
                mean_slope > MAX_BUILDING_SLOPE or shallow_water > HOUSE_SIZE * HOUSE_SIZE * 0.28):
                continue
            ground_y = max(MIN_BUILDING_GROUND_Y, int(round(float(np.median(patch)))) - 1)
            house_sites.append(BuildingSite(
                x=x, z=z, size=HOUSE_SIZE, ground_y=ground_y,
                coverage=coverage, slope=mean_slope, height_range=height_range,
                shallow_water_cells=shallow_water,
                terrain_class=str(terrain.terrain_class[x, z]),
                suitability=float(terrain.suitability[x, z])
            ))

    # Apartments (RELAXED THRESHOLDS)
    half = APARTMENT_SIZE // 2
    for x in range(half, h - half):
        for z in range(half, w - half):
            patch = heightmap[x-half:x+half+1, z-half:z+half+1]
            patch_slope = terrain.slope[x-half:x+half+1, z-half:z+half+1]
            height_range = float(np.ptp(patch))
            mean_slope = float(np.mean(patch_slope))
            coverage = float(np.mean(patch >= MIN_BUILDING_GROUND_Y))
            shallow_water = count_water_exposed_cells(heightmap, x, z, APARTMENT_SIZE)
            # MODIFIED: using relaxed constants
            if (coverage < APARTMENT_MIN_COVERAGE or
                height_range > APARTMENT_MAX_HEIGHT_RANGE or
                mean_slope > APARTMENT_MAX_SLOPE or
                shallow_water > APARTMENT_SIZE * APARTMENT_SIZE * APARTMENT_MAX_WATER_RATIO):
                continue
            ground_y = max(MIN_BUILDING_GROUND_Y, int(round(float(np.median(patch)))) - 1)
            apartment_sites.append(BuildingSite(
                x=x, z=z, size=APARTMENT_SIZE, ground_y=ground_y,
                coverage=coverage, slope=mean_slope, height_range=height_range,
                shallow_water_cells=shallow_water,
                terrain_class=str(terrain.terrain_class[x, z]),
                suitability=float(terrain.suitability[x, z]) * APARTMENT_FREQUENCY_FACTOR  # boosted
            ))

    return house_sites, apartment_sites


# =============================================================================
# 3D ROAD GENERATION PIPELINE (Tasks 1–16)
# =============================================================================

def build_3d_road_cost_map(terrain: TerrainAnalysis, domain: np.ndarray) -> np.ndarray:
    """Task 1: 3D-aware cost map. Penalizes vertical variance (cut/fill effort)."""
    heightmap = terrain.elevation
    h, w = heightmap.shape

    # Local vertical variance (roughness of elevation over a 5x5 window)
    local_mean = gaussian_filter(heightmap, sigma=2.0)
    local_sq_mean = gaussian_filter(heightmap * heightmap, sigma=2.0)
    variance = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    vertical_roughness = np.sqrt(variance)

    # Combine costs: slope + roughness + vertical effort
    cost = (terrain.slope * 2.0) + (terrain.roughness * 0.5) + (vertical_roughness * 0.8)

    # Domain mask: impossible cells become infinite
    cost[~domain] = np.inf
    cost[terrain.terrain_class == "water"] = np.inf

    # Normalize so the minimum flat area is ~1.0
    finite = cost[np.isfinite(cost)]
    if finite.size > 0:
        cost = cost / (np.percentile(finite, 5) + 1e-6)

    return np.clip(cost, 1.0, 1e6)


def identify_road_landmarks(city_center: tuple[int, int], terrain: TerrainAnalysis,
                            house_sites: List[BuildingSite],
                            apartment_sites: List[BuildingSite]) -> List[tuple[int, int]]:
    """Task 2: Identify key POIs (city center + 3–5 sub-centers from building site clusters)."""
    pois = [city_center]
    all_sites = house_sites + apartment_sites

    if not all_sites:
        return pois

    # Filter high-suitability sites
    high_quality = [s for s in all_sites if s.suitability > 0.55]
    if len(high_quality) < 3:
        high_quality = sorted(all_sites, key=lambda s: s.suitability, reverse=True)[:5]

    # Simple grid-based clustering: divide area into 4 quadrants and take the best in each
    h, w = terrain.elevation.shape
    quadrants = [
        (0, 0, h//2, w//2),
        (0, w//2, h//2, w),
        (h//2, 0, h, w//2),
        (h//2, w//2, h, w),
    ]

    for qx1, qz1, qx2, qz2 in quadrants:
        candidates = [s for s in high_quality if qx1 <= s.x < qx2 and qz1 <= s.z < qz2]
        if candidates:
            best = max(candidates, key=lambda s: s.suitability)
            if all(distance_2d(best.x, best.z, px, pz) > 30 for px, pz in pois):
                pois.append((best.x, best.z))

    return pois[:5]  # Limit to 5 sub-centers


def astar_path(cost_map: np.ndarray, start: tuple[int, int], end: tuple[int, int]) -> Optional[List[tuple[int, int]]]:
    """Task 3: Standard A* pathfinding on a 2D grid with np.inf barriers."""
    h, w = cost_map.shape
    sx, sz = int(round(start[0])), int(round(start[1]))
    ex, ez = int(round(end[0])), int(round(end[1]))

    if not (0 <= sx < h and 0 <= sz < w) or not (0 <= ex < h and 0 <= ez < w):
        return None
    if np.isinf(cost_map[sx, sz]) or np.isinf(cost_map[ex, ez]):
        return None

    open_set = [(0, sx, sz)]
    came_from = {}
    g_score = {(sx, sz): 0}
    f_score = {(sx, sz): abs(sx - ex) + abs(sz - ez)}

    while open_set:
        _, cx, cz = heapq.heappop(open_set)
        if (cx, cz) == (ex, ez):
            path = []
            while (cx, cz) in came_from:
                path.append((cx, cz))
                cx, cz = came_from[(cx, cz)]
            path.append((sx, sz))
            return path[::-1]

        for dx, dz in ((1,0), (-1,0), (0,1), (0,-1)):
            nx, nz = cx + dx, cz + dz
            if not (0 <= nx < h and 0 <= nz < w):
                continue
            if np.isinf(cost_map[nx, nz]):
                continue
            tentative_g = g_score[(cx, cz)] + cost_map[nx, nz]
            if tentative_g < g_score.get((nx, nz), float('inf')):
                came_from[(nx, nz)] = (cx, cz)
                g_score[(nx, nz)] = tentative_g
                f = tentative_g + abs(nx - ex) + abs(nz - ez)
                f_score[(nx, nz)] = f
                heapq.heappush(open_set, (f, nx, nz))

    return None


def greedy_steiner_tree(pois: List[tuple[int, int]], cost_map: np.ndarray) -> List[List[tuple[int, int]]]:
    """Tasks 4–5: Greedy Steiner tree approximation. Returns list of paths."""
    if len(pois) <= 1:
        return []

    connected = [0]
    unconnected = set(range(1, len(pois)))
    selected_paths = []

    while unconnected:
        best_dist = float('inf')
        best_idx = None
        best_path = None

        for c_idx in connected:
            for u_idx in unconnected:
                path = astar_path(cost_map, pois[c_idx], pois[u_idx])
                if path is None:
                    continue
                dist = len(path)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = u_idx
                    best_path = path

        if best_path is None:
            break

        selected_paths.append(best_path)
        unconnected.remove(best_idx)
        connected.append(best_idx)

    return selected_paths


def profile_centerline(path: List[tuple[int, int]], heightmap: np.ndarray,
                       max_step: float = 1.0, smooth_sigma: float = 1.5) -> List[tuple[int, int, int]]:
    """Task 7: Smooth Y-profile and enforce max gradient. Returns (x,z,target_y)."""
    if len(path) < 2:
        return []

    xs = [p[0] for p in path]
    zs = [p[1] for p in path]
    raw_ys = np.array([heightmap[int(round(x)), int(round(z))] for x, z in zip(xs, zs)], dtype=float)

    if len(raw_ys) > 3:
        smoothed = gaussian_filter1d(raw_ys, sigma=smooth_sigma)
    else:
        smoothed = raw_ys

    profiled = []
    for i, (x, z) in enumerate(zip(xs, zs)):
        if i == 0:
            target_y = int(round(smoothed[i]))
        else:
            prev_y = profiled[-1][2]
            ideal = int(round(smoothed[i]))
            diff = ideal - prev_y
            if diff > max_step:
                target_y = prev_y + int(math.floor(max_step))
            elif diff < -max_step:
                target_y = prev_y - int(math.floor(max_step))
            else:
                target_y = ideal
        profiled.append((int(x), int(z), target_y))

    return profiled


def build_swath_map(profiled_path: List[tuple[int, int, int]]) -> Dict[tuple[int, int], int]:
    """Task 8: Project centerline to a 3-block-wide swath. Returns (x,z)->target_y."""
    if len(profiled_path) < 2:
        return {}

    swath = {}

    def bresenham(x0, z0, x1, z1):
        cells = []
        dx = abs(x1 - x0)
        dz = abs(z1 - z0)
        sx = 1 if x0 < x1 else -1
        sz = 1 if z0 < z1 else -1
        err = dx - dz
        x, z = x0, z0
        while True:
            cells.append((x, z))
            if x == x1 and z == z1:
                break
            e2 = 2 * err
            if e2 > -dz:
                err -= dz
                x += sx
            if e2 < dx:
                err += dx
                z += sz
        return cells

    for i in range(len(profiled_path) - 1):
        x1, z1, y1 = profiled_path[i]
        x2, z2, y2 = profiled_path[i+1]

        dx, dz = x2 - x1, z2 - z1
        length = math.hypot(dx, dz)
        if length < 0.01:
            continue

        ux, uz = dx / length, dz / length
        px, pz = -uz, ux

        for offset in (-1, 0, 1):
            sx = int(round(x1 + px * offset))
            sz = int(round(z1 + pz * offset))
            ex = int(round(x2 + px * offset))
            ez = int(round(z2 + pz * offset))
            line = bresenham(sx, sz, ex, ez)
            for (lx, lz) in line:
                swath[(lx, lz)] = y1

    return swath


def execute_road_carving(editor: Editor, buildArea: Box, swath_map: Dict[tuple[int, int], int],
                         heightmap: np.ndarray) -> None:
    """Tasks 9–12: Bulk cut, fill, base, and surface placement (batched)."""
    if not swath_map:
        return

    cut_blocks = []
    fill_blocks = []
    base_blocks = []
    road_blocks = []

    for (x, z), target_y in swath_map.items():
        if x < 0 or z < 0 or x >= heightmap.shape[0] or z >= heightmap.shape[1]:
            continue

        surface_y = int(round(heightmap[x, z]))
        if surface_y < SEA_LEVEL:
            surface_y = SEA_LEVEL - 1

        if surface_y > target_y:
            for y in range(target_y + 1, surface_y + 1):
                cut_blocks.append(local_position_to_global(buildArea, x, y, z))

        if surface_y < target_y - 1:
            for y in range(surface_y + 1, target_y):
                fill_blocks.append(local_position_to_global(buildArea, x, y, z))

        base_blocks.append(local_position_to_global(buildArea, x, target_y - 1, z))
        road_blocks.append(local_position_to_global(buildArea, x, target_y, z))

    log(f"Road carving: {len(cut_blocks)} cut, {len(fill_blocks)} fill, {len(base_blocks)} base, {len(road_blocks)} surface")

    if cut_blocks:
        place_blocks_safe(editor, cut_blocks, Block("air"))
    if fill_blocks:
        place_blocks_safe(editor, fill_blocks, Block("stone"))
    if base_blocks:
        place_blocks_safe(editor, base_blocks, Block("dirt"))
    if road_blocks:
        place_blocks_safe(editor, road_blocks, ROAD_BLOCK)

    try:
        editor.flushBuffer()
    except Exception:
        pass


def place_retaining_walls_3d(editor: Editor, buildArea: Box, swath_map: Dict[tuple[int, int], int],
                             heightmap: np.ndarray) -> None:
    """Task 13: Place retaining walls along the outer edge of the road swath."""
    if not swath_map:
        return

    wall_blocks = []
    swath_set = set(swath_map.keys())

    for (x, z), target_y in swath_map.items():
        for nx, nz in ((x-1,z), (x+1,z), (x,z-1), (x,z+1)):
            if (nx, nz) in swath_set:
                continue
            if nx < 0 or nz < 0 or nx >= heightmap.shape[0] or nz >= heightmap.shape[1]:
                continue

            surface_y = int(round(heightmap[nx, nz]))
            if surface_y > target_y + 1:
                for y in range(target_y + 1, surface_y + 1):
                    wall_blocks.append(local_position_to_global(buildArea, nx, y, nz))
            elif surface_y < target_y - 2:
                for y in range(surface_y + 1, target_y):
                    wall_blocks.append(local_position_to_global(buildArea, nx, y, nz))

    if wall_blocks:
        log(f"Placing {len(wall_blocks)} retaining wall blocks...")
        place_blocks_safe(editor, wall_blocks, RETAINING_WALL_BLOCK)
        try:
            editor.flushBuffer()
        except Exception:
            pass


def add_road_stair_transitions(editor: Editor, buildArea: Box,
                               profiled_path: List[tuple[int, int, int]]) -> None:
    """Task 14: Replace steep flat blocks with stairs for walkability."""
    if len(profiled_path) < 2:
        return

    stair_blocks = []
    for i in range(len(profiled_path) - 1):
        x1, z1, y1 = profiled_path[i]
        x2, z2, y2 = profiled_path[i+1]

        diff = y2 - y1
        if abs(diff) <= 1:
            continue

        dx, dz = x2 - x1, z2 - z1
        if abs(dx) >= abs(dz):
            facing = "east" if dx > 0 else "west"
        else:
            facing = "south" if dz > 0 else "north"

        if diff > 0:
            pos = local_position_to_global(buildArea, x1, y1, z1)
            stair_blocks.append((pos, Block("stone_brick_stairs", {"facing": facing, "half": "bottom"})))
        else:
            opposite = {"east": "west", "west": "east", "south": "north", "north": "south"}[facing]
            pos = local_position_to_global(buildArea, x2, y2, z2)
            stair_blocks.append((pos, Block("stone_brick_stairs", {"facing": opposite, "half": "bottom"})))

    if stair_blocks:
        log(f"Placing {len(stair_blocks)} stair transitions...")
        for pos, blk in stair_blocks:
            editor.placeBlock(pos, blk)
        try:
            editor.flushBuffer()
        except Exception:
            pass


def override_heightmap_for_roads(heightmap: np.ndarray, swath_map: Dict[tuple[int, int], int]) -> np.ndarray:
    """Task 15: Produce a modified heightmap where road cells are flattened."""
    if not swath_map:
        return heightmap.copy()

    adjusted = heightmap.copy()
    for (x, z), target_y in swath_map.items():
        if 0 <= x < adjusted.shape[0] and 0 <= z < adjusted.shape[1]:
            adjusted[x, z] = float(target_y + 1)
    return adjusted


def generate_3d_road_network(editor: Editor, buildArea: Box,
                             terrain: TerrainAnalysis, city_center: tuple[int, int],
                             house_sites: List[BuildingSite], apartment_sites: List[BuildingSite],
                             domain: np.ndarray, seed: int) -> Tuple[set, np.ndarray, Dict]:
    """
    Complete 3D road generation pipeline (Tasks 1–16).
    Returns: (road_cells, adjusted_heightmap, swath_map)
    """
    log("=== Generating 3D Road Network ===")

    # Phase 0
    log("  Building 3D cost map...")
    cost_map = build_3d_road_cost_map(terrain, domain)

    log("  Identifying road landmarks...")
    pois = identify_road_landmarks(city_center, terrain, house_sites, apartment_sites)
    log(f"    Found {len(pois)} landmarks.")

    # Phase 1
    log("  Building skeleton via greedy Steiner tree...")
    skeleton_paths = greedy_steiner_tree(pois, cost_map)
    log(f"    Generated {len(skeleton_paths)} skeleton paths.")

    # Phase 2
    log("  Profiling centerlines (Y-axis)...")
    profiled_paths = []
    for path in skeleton_paths:
        profiled = profile_centerline(path, terrain.elevation)
        if profiled:
            profiled_paths.append(profiled)
    log(f"    Profiled {len(profiled_paths)} paths.")

    log("  Building 3D swath map...")
    swath_map = {}
    for prof in profiled_paths:
        swath_map.update(build_swath_map(prof))
    log(f"    Swath covers {len(swath_map)} blocks.")

    if not swath_map:
        log("WARNING: Swath map is empty. Falling back to empty road set.")
        return set(), terrain.elevation.copy(), {}

    # Phase 3
    log("  Executing cut, fill, base, and surface...")
    execute_road_carving(editor, buildArea, swath_map, terrain.elevation)

    # Phase 4
    log("  Placing retaining walls...")
    place_retaining_walls_3d(editor, buildArea, swath_map, terrain.elevation)

    log("  Adding stair transitions...")
    for prof in profiled_paths:
        add_road_stair_transitions(editor, buildArea, prof)

    # Phase 5
    log("  Overriding heightmap for building placement...")
    adjusted_heightmap = override_heightmap_for_roads(terrain.elevation, swath_map)

    road_cells = set(swath_map.keys())
    log(f"  Road cells: {len(road_cells)}")

    log("=== 3D Road Network Generation Complete ===")
    return road_cells, adjusted_heightmap, swath_map


# =============================================================================
# OLD ROAD NETWORK FUNCTIONS (DEPRECATED, KEPT FOR REFERENCE)
# =============================================================================

def point_inside_domain(x: float, z: float, domain: np.ndarray) -> bool:
    ix, iz = int(round(x)), int(round(z))
    if ix < 0 or iz < 0 or ix >= domain.shape[0] or iz >= domain.shape[1]:
        return False
    return bool(domain[ix, iz])


def terrain_direction_bias(x: float, z: float, terrain: TerrainAnalysis,
                           direction: tuple[float, float]) -> tuple[float, float]:
    ix = max(1, min(terrain.elevation.shape[0] - 2, int(round(x))))
    iz = max(1, min(terrain.elevation.shape[1] - 2, int(round(z))))
    dx = (terrain.smoothed[ix+1, iz] - terrain.smoothed[ix-1, iz]) / 2.0
    dz = (terrain.smoothed[ix, iz+1] - terrain.smoothed[ix, iz-1]) / 2.0
    desired_x = direction[0] - dx * ROAD_TERRAIN_SLOPE_PENALTY
    desired_z = direction[1] - dz * ROAD_TERRAIN_SLOPE_PENALTY
    roughness = float(terrain.roughness[ix, iz])
    roughness_factor = 1.0 / (1.0 + roughness * ROAD_ROUGHNESS_PENALTY)
    desired_x *= roughness_factor
    desired_z *= roughness_factor
    length = math.hypot(desired_x, desired_z)
    if length == 0:
        return direction
    return (desired_x / length, desired_z / length)


def generate_branch(start_x: float, start_z: float, initial_direction: tuple[float, float],
                    depth: int, width: int, terrain: TerrainAnalysis, domain: np.ndarray,
                    rng: random.Random) -> Optional[RoadBranch]:
    nodes = []
    x, z = float(start_x), float(start_z)
    direction = initial_direction
    length = rng.randint(ROAD_MIN_LENGTH, ROAD_MAX_LENGTH)
    for _ in range(0, length, ROAD_STEP):
        if not point_inside_domain(x, z, domain):
            break
        ix, iz = int(round(x)), int(round(z))
        if ix < 0 or iz < 0 or ix >= terrain.slope.shape[0] or iz >= terrain.slope.shape[1]:
            break
        if float(terrain.slope[ix, iz]) > ROAD_MAX_TERRAIN_SLOPE:
            break
        nodes.append(RoadNode(x=x, z=z, depth=depth, width=width))
        direction = terrain_direction_bias(x, z, terrain, direction)
        angle_change = rng.uniform(-0.18, 0.18)
        cos_a, sin_a = math.cos(angle_change), math.sin(angle_change)
        direction = (direction[0]*cos_a - direction[1]*sin_a,
                     direction[0]*sin_a + direction[1]*cos_a)
        x += direction[0] * ROAD_STEP
        z += direction[1] * ROAD_STEP
    if len(nodes) < 3:
        return None
    return RoadBranch(nodes=nodes, depth=depth, width=width)


def generate_child_branches(parent: RoadBranch, terrain: TerrainAnalysis,
                            domain: np.ndarray, rng: random.Random) -> list[RoadBranch]:
    children = []
    if parent.depth >= 2:
        return children
    stride = max(1, len(parent.nodes) // 8)
    for node in parent.nodes[::stride]:
        if rng.random() > ROAD_CHILD_BRANCH_PROBABILITY:
            continue
        angle = rng.choice([math.pi/2, -math.pi/2])
        idx = parent.nodes.index(node)
        if idx <= 0:
            continue
        prev = parent.nodes[idx-1]
        direction = (node.x - prev.x, node.z - prev.z)
        length = math.hypot(direction[0], direction[1])
        if length == 0:
            continue
        direction = (direction[0]/length, direction[1]/length)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        child_dir = (direction[0]*cos_a - direction[1]*sin_a,
                     direction[0]*sin_a + direction[1]*cos_a)
        child = generate_branch(node.x, node.z, child_dir,
                                parent.depth+1, max(ROAD_BASE_WIDTH, parent.width-2),
                                terrain, domain, rng)
        if child is not None:
            children.append(child)
    return children


def generate_road_network(city_center: tuple[int, int], terrain: TerrainAnalysis,
                          domain: np.ndarray, seed: int) -> list[RoadBranch]:
    rng = random.Random(seed)
    cx, cz = city_center
    branches = []
    directions = [(1.0,0.0), (-1.0,0.0), (0.0,1.0), (0.0,-1.0)]
    rng.shuffle(directions)
    for d in directions:
        width = rng.choice([ROAD_MAIN_WIDTH, ROAD_MAIN_WIDTH, ROAD_CORE_WIDTH])
        branch = generate_branch(cx, cz, d, 0, width, terrain, domain, rng)
        if branch is not None:
            branches.append(branch)
            if rng.random() < ROAD_BRANCH_PROBABILITY:
                branches.extend(generate_child_branches(branch, terrain, domain, rng))
    return branches


def add_road_disk(road_cells: set, center_x: int, center_z: int, width: int) -> None:
    radius = max(0, (width - 1) // 2)
    for x in range(center_x - radius, center_x + radius + 1):
        for z in range(center_z - radius, center_z + radius + 1):
            if (x - center_x)**2 + (z - center_z)**2 <= radius**2:
                road_cells.add((x, z))


def rasterize_road_branch(branch: RoadBranch) -> set[tuple[int, int]]:
    cells = set()
    for node in branch.nodes:
        add_road_disk(cells, int(round(node.x)), int(round(node.z)), node.width)
    return cells


def rasterize_roads(branches: list[RoadBranch]) -> set[tuple[int, int]]:
    cells = set()
    for b in branches:
        cells.update(rasterize_road_branch(b))
    return cells


def build_road_field(road_cells: set[tuple[int, int]], shape: tuple[int, int]) -> RoadField:
    h, w = shape
    road_mask = np.ones(shape, dtype=bool)
    for x, z in road_cells:
        if 0 <= x < h and 0 <= z < w:
            road_mask[x, z] = False
    dist, indices = distance_transform_edt(road_mask, return_indices=True)
    return RoadField(distance=dist, nearest_x=indices[0], nearest_z=indices[1],
                     nearest_width=np.zeros(shape, dtype=float))


# =============================================================================
# BUILDING / ROAD COLLISION
# =============================================================================

def building_footprint_cells(candidate: BuildingCandidate, buffer: int = 0) -> set[tuple[int, int]]:
    half = candidate.size // 2
    cells = set()
    for x in range(candidate.x - half - buffer, candidate.x + half + buffer + 1):
        for z in range(candidate.z - half - buffer, candidate.z + half + buffer + 1):
            cells.add((x, z))
    return cells


def footprint_overlaps_road(candidate: BuildingCandidate, road_cells: set[tuple[int, int]],
                            buffer: int = 1) -> bool:
    for cell in building_footprint_cells(candidate, buffer):
        if cell in road_cells:
            return True
    return False


# =============================================================================
# ORGANIC GROWTH ALGORITHM (MODIFIED to boost apartments)
# =============================================================================

def compute_growth_score(site: BuildingSite, road_field: RoadField,
                         placed_buildings: List[BuildingCandidate],
                         city_center: tuple[int, int],
                         terrain: TerrainAnalysis,
                         rng: random.Random) -> float:
    x, z = site.x, site.z
    base_score = site.suitability
    road_dist = float(road_field.distance[x, z])
    ideal = (HOUSE_ROAD_DISTANCE_MIN + HOUSE_ROAD_DISTANCE_MAX) / 2.0
    road_score = 1.0 - min(1.0, abs(road_dist - ideal) / ideal)
    nearby = 0
    for b in placed_buildings:
        if abs(b.x - x) + abs(b.z - z) < 15:
            nearby += 1
    cluster_bonus = nearby * GROWTH_CLUSTER_BONUS
    center_dist = distance_2d(x, z, city_center[0], city_center[1])
    distance_penalty = center_dist * GROWTH_DISTANCE_DECAY
    noise = rng.uniform(-GROWTH_RANDOMNESS, GROWTH_RANDOMNESS)
    class_bonus = 0.0
    if site.terrain_class == "plateau": class_bonus += 0.3
    elif site.terrain_class == "valley": class_bonus += 0.15
    elif site.terrain_class == "waterfront": class_bonus += 0.05
    elif site.terrain_class == "ridge": class_bonus -= 0.2
    elif site.terrain_class in ("rugged", "steep_slope"): class_bonus -= 0.5

    # MODIFIED: extra boost for apartment sites
    if site.size == APARTMENT_SIZE:
        base_score *= APARTMENT_FREQUENCY_FACTOR

    return base_score * 2.0 + road_score * 1.5 + cluster_bonus - distance_penalty + class_bonus + noise


def grow_settlement(house_sites: List[BuildingSite],
                    apartment_sites: List[BuildingSite],
                    terrain: TerrainAnalysis,
                    city_center: tuple[int, int],
                    road_field: RoadField,
                    road_cells: set[tuple[int, int]],
                    seed: int,
                    max_buildings: int = GROWTH_MAX_BUILDINGS_EVAL) -> tuple[List[BuildingCandidate], List[BuildingCandidate]]:
    rng = random.Random(seed + 12345)
    site_pool: Dict[tuple[int, int], BuildingSite] = {}
    for site in house_sites:
        site_pool[(site.x, site.z)] = site
    for site in apartment_sites:
        if (site.x, site.z) not in site_pool:
            site_pool[(site.x, site.z)] = site

    cell_size = 20
    grid: Dict[tuple[int, int], List[tuple[int, int]]] = {}
    for (x, z) in site_pool.keys():
        cx, cz = x // cell_size, z // cell_size
        grid.setdefault((cx, cz), []).append((x, z))

    def get_neighbours(x: int, z: int, radius: int) -> List[tuple[int, int]]:
        min_cx = (x - radius) // cell_size
        max_cx = (x + radius) // cell_size
        min_cz = (z - radius) // cell_size
        max_cz = (z + radius) // cell_size
        result = []
        for cx in range(min_cx, max_cx + 1):
            for cz in range(min_cz, max_cz + 1):
                for (sx, sz) in grid.get((cx, cz), []):
                    if abs(sx - x) + abs(sz - z) <= radius:
                        result.append((sx, sz))
        return result

    frontier: List[tuple[float, int, int]] = []
    center_x, center_z = city_center
    initial_radius = 30

    score_cache: Dict[tuple[int, int], float] = {}
    def get_score(x: int, z: int, placed: List[BuildingCandidate]) -> float:
        key = (x, z)
        if key not in score_cache:
            site = site_pool.get(key)
            if site is None:
                score_cache[key] = -float('inf')
            else:
                score_cache[key] = compute_growth_score(site, road_field, placed,
                                                        city_center, terrain, rng)
        return score_cache[key]

    for (x, z) in site_pool.keys():
        if distance_2d(x, z, center_x, center_z) < initial_radius:
            test = BuildingCandidate(x=x, z=z, size=HOUSE_SIZE, ground_y=0,
                                     orientation="north", distance_to_road=0.0,
                                     slope=0.0, height_range=0.0, shallow_water_cells=0,
                                     score=0.0)
            if footprint_overlaps_road(test, road_cells, buffer=1):
                continue
            score = get_score(x, z, [])
            heapq.heappush(frontier, (-score, x, z))

    if not frontier:
        best_score = -float('inf')
        best_site = None
        for (x,z), site in site_pool.items():
            test = BuildingCandidate(x=x, z=z, size=site.size, ground_y=0,
                                     orientation="north", distance_to_road=0.0,
                                     slope=0.0, height_range=0.0, shallow_water_cells=0,
                                     score=0.0)
            if footprint_overlaps_road(test, road_cells, buffer=1):
                continue
            sc = get_score(x, z, [])
            if sc > best_score:
                best_score = sc
                best_site = site
        if best_site is not None:
            heapq.heappush(frontier, (-best_score, best_site.x, best_site.z))

    occupied_cells: set[tuple[int, int]] = set()
    selected_houses: List[BuildingCandidate] = []
    selected_apartments: List[BuildingCandidate] = []
    placed_buildings: List[BuildingCandidate] = []
    visited: set[tuple[int, int]] = set()

    iteration = 0
    while frontier and iteration < max_buildings:
        neg_score, x, z = heapq.heappop(frontier)
        score = -neg_score
        if (x, z) not in site_pool:
            continue
        site = site_pool[(x, z)]
        test = BuildingCandidate(x=x, z=z, size=site.size, ground_y=site.ground_y,
                                 orientation="north", distance_to_road=0.0,
                                 slope=site.slope, height_range=site.height_range,
                                 shallow_water_cells=site.shallow_water_cells,
                                 score=0.0)
        if any(cell in occupied_cells for cell in building_footprint_cells(test, 0)):
            continue
        if footprint_overlaps_road(test, road_cells, 1):
            continue

        # MODIFIED: apartment decision logic (relaxed)
        building_type = "house"
        if site.size == APARTMENT_SIZE:
            dist_to_center = distance_2d(x, z, city_center[0], city_center[1])
            house_count = sum(1 for h in selected_houses if abs(h.x - x) + abs(h.z - z) < 15)
            # Lower density threshold and larger radius
            if (len(selected_apartments) < MAX_APARTMENTS and
                dist_to_center < APARTMENT_MAX_DIST_FROM_CENTER and
                house_count >= GROWTH_APARTMENT_DENSITY_THRESHOLD * 0.7):   # effectively ~2.1
                building_type = "apartment"
            else:
                continue   # skip this site if not selected as apartment

        candidate = BuildingCandidate(
            x=x, z=z, size=site.size, ground_y=site.ground_y,
            orientation="north",
            distance_to_road=float(road_field.distance[x, z]),
            slope=site.slope, height_range=site.height_range,
            shallow_water_cells=site.shallow_water_cells,
            score=score,
            building_type=building_type,
            terrain_class=site.terrain_class,
            district="residential"
        )

        if building_type == "house":
            selected_houses.append(candidate)
        else:
            selected_apartments.append(candidate)

        occupied_cells.update(building_footprint_cells(candidate, 0))
        placed_buildings.append(candidate)
        visited.add((x, z))

        for (nx, nz) in get_neighbours(x, z, radius=20):
            if (nx, nz) in visited:
                continue
            if (nx, nz) not in site_pool:
                continue
            ns = site_pool[(nx, nz)]
            test_n = BuildingCandidate(x=nx, z=nz, size=ns.size, ground_y=ns.ground_y,
                                       orientation="north", distance_to_road=0.0,
                                       slope=ns.slope, height_range=ns.height_range,
                                       shallow_water_cells=ns.shallow_water_cells,
                                       score=0.0)
            if any(cell in occupied_cells for cell in building_footprint_cells(test_n, 0)):
                continue
            if footprint_overlaps_road(test_n, road_cells, 1):
                continue
            new_score = get_score(nx, nz, placed_buildings)
            heapq.heappush(frontier, (-new_score, nx, nz))
            visited.add((nx, nz))

        iteration += 1

    return selected_houses, selected_apartments


# =============================================================================
# ROAD NETWORK EVALUATION (DEPRECATED, KEPT FOR REFERENCE)
# =============================================================================

def evaluate_road_network(branches: list[RoadBranch], road_cells: set[tuple[int, int]],
                          house_sites: list[BuildingSite], apartment_sites: list[BuildingSite],
                          terrain: TerrainAnalysis, city_center: tuple[int, int],
                          seed: int) -> RoadNetworkEvaluation:
    road_field = build_road_field(road_cells, terrain.elevation.shape)
    houses, apartments = grow_settlement(
        house_sites, apartment_sites, terrain, city_center,
        road_field, road_cells, seed,
        max_buildings=GROWTH_MAX_BUILDINGS_EVAL
    )
    total_quality = sum(h.score for h in houses) + sum(a.score for a in apartments)
    score = (len(houses), len(apartments), total_quality, -len(road_cells), -len(branches))
    return RoadNetworkEvaluation(branches=branches, road_cells=road_cells,
                                 houses=houses, apartments=apartments, score=score)


def find_best_road_network(city_center: tuple[int, int], terrain: TerrainAnalysis,
                           domain: np.ndarray, house_sites: list[BuildingSite],
                           apartment_sites: list[BuildingSite], seed: int) -> RoadNetworkEvaluation:
    best = None
    start_time = time.time()
    for idx in range(ROAD_NETWORK_CANDIDATES):
        net_seed = seed + idx * 10007
        log(f"  Evaluating network {idx+1}/{ROAD_NETWORK_CANDIDATES}...")
        branches = generate_road_network(city_center, terrain, domain, net_seed)
        road_cells = rasterize_roads(branches)
        eval = evaluate_road_network(branches, road_cells, house_sites, apartment_sites,
                                     terrain, city_center, net_seed)
        log(f"    Houses: {len(eval.houses)}, Apartments: {len(eval.apartments)}, Road cells: {len(eval.road_cells)}")
        if best is None or eval.score > best.score:
            best = eval
    elapsed = time.time() - start_time
    log(f"Road network search completed in {elapsed:.1f}s")
    if best is None:
        best = RoadNetworkEvaluation([], set(), [], [], (0,0,0.0,0,0))
    return best


# =============================================================================
# BUILDING GENERATOR LIBRARY IMPORTER
# =============================================================================

def load_building_generators():
    try:
        buildings_lib = importlib.import_module("BuildingsLib")
    except ImportError:
        return None, None
    house_gen = None
    apt_gen = None
    for mod_info in pkgutil.iter_modules(buildings_lib.__path__):
        mod = importlib.import_module(f"{buildings_lib.__name__}.{mod_info.name}")
        if hasattr(mod, "generate_house_01_small"):
            house_gen = getattr(mod, "generate_house_01_small")
        if hasattr(mod, "generate_apartment_02_med"):
            apt_gen = getattr(mod, "generate_apartment_02_med")
    return house_gen, apt_gen


# =============================================================================
# BUILDING PLACEMENT
# =============================================================================

def candidate_to_build_position(candidate: BuildingCandidate) -> tuple[int, int, int]:
    """Return the lower‑left corner of the footprint (start coordinate for generator)."""
    half = candidate.size // 2
    return (candidate.x - half, 0, candidate.z - half)


def place_house(editor, buildArea, candidate, house_generator) -> bool:
    if house_generator is None:
        return False
    try:
        house_generator(editor, buildArea, candidate_to_build_position(candidate),
                        buildOrient=candidate.orientation,
                        ground_height=candidate.ground_y,
                        batch_size=BUILDING_BATCH_SIZE,
                        verbose=VERBOSE)
        return True
    except Exception as e:
        log(f"House generation failed at ({candidate.x}, {candidate.z}): {e}")
        return False


def place_apartment(editor, buildArea, candidate, apartment_generator) -> bool:
    if apartment_generator is None:
        return False
    try:
        apartment_generator(editor, buildArea, candidate_to_build_position(candidate),
                            buildOrient=candidate.orientation,
                            ground_height=candidate.ground_y,
                            floors=2,
                            batch_size=BUILDING_BATCH_SIZE,
                            verbose=VERBOSE)
        return True
    except Exception as e:
        log(f"Apartment generation failed at ({candidate.x}, {candidate.z}): {e}")
        return False


def place_selected_buildings(editor, buildArea, houses, apartments, house_gen, apt_gen) -> tuple[int, int]:
    placed_h = placed_a = 0
    for h in houses:
        if place_house(editor, buildArea, h, house_gen):
            placed_h += 1
    for a in apartments:
        if place_apartment(editor, buildArea, a, apt_gen):
            placed_a += 1
    return placed_h, placed_a


# =============================================================================
# EMERGENCY BUILDING
# =============================================================================

def emergency_site_cost(heightmap: np.ndarray, x: int, z: int, size: int,
                        road_field: Optional[RoadField]) -> Optional[float]:
    half = size // 2
    min_x = max(0, x - half); max_x = min(heightmap.shape[0], x + half + 1)
    min_z = max(0, z - half); max_z = min(heightmap.shape[1], z + half + 1)
    if min_x >= max_x or min_z >= max_z:
        return None
    patch = heightmap[min_x:max_x, min_z:max_z]
    median = float(np.median(patch))
    dev = float(np.max(np.abs(patch - median)))
    h_range = float(np.ptp(patch))
    slope = float(np.mean(terrain_slope_map(patch)))
    water = float(np.mean(patch <= SEA_LEVEL + 1))
    road_pen = 0.0
    if road_field is not None:
        rd = float(road_field.distance[x, z])
        road_pen = rd * 0.25 if rd > EMERGENCY_MAX_ROAD_DISTANCE else rd * 0.05
    return dev * 5.0 + h_range * 2.0 + slope * 3.0 + water * 100.0 + road_pen


def choose_emergency_building_site(heightmap: np.ndarray, city_center: tuple[int, int],
                                   road_field: Optional[RoadField],
                                   road_cells: Optional[set[tuple[int, int]]]) -> Optional[BuildingCandidate]:
    cx, cz = city_center
    radius = EMERGENCY_SEARCH_RADIUS
    half = HOUSE_SIZE // 2
    min_x = max(half, cx - radius)
    max_x = min(heightmap.shape[0] - half, cx + radius + 1)
    min_z = max(half, cz - radius)
    max_z = min(heightmap.shape[1] - half, cz + radius + 1)
    best = None
    best_cost = float('inf')
    for x in range(min_x, max_x):
        for z in range(min_z, max_z):
            if road_cells is not None:
                test = BuildingCandidate(x=x, z=z, size=HOUSE_SIZE, ground_y=0,
                                         orientation="north", distance_to_road=0.0,
                                         slope=0.0, height_range=0.0, shallow_water_cells=0,
                                         score=0.0)
                if footprint_overlaps_road(test, road_cells, EMERGENCY_ROAD_BUFFER):
                    continue
            cost = emergency_site_cost(heightmap, x, z, HOUSE_SIZE, road_field)
            if cost is None:
                continue
            cost += distance_2d(x, z, cx, cz) * 0.03
            if cost < best_cost:
                patch = heightmap[x-half:x+half+1, z-half:z+half+1]
                ground_y = max(MIN_BUILDING_GROUND_Y, int(round(float(np.median(patch)))) - 1)
                orient = choose_building_orientation(x, z, road_field) if road_field is not None else "north"
                best = BuildingCandidate(x=x, z=z, size=HOUSE_SIZE, ground_y=ground_y,
                                         orientation=orient,
                                         distance_to_road=float(road_field.distance[x, z]) if road_field is not None else float('inf'),
                                         slope=0.0, height_range=0.0, shallow_water_cells=0,
                                         score=-cost, building_type="house",
                                         terrain_class="emergency", district="residential")
                best_cost = cost
    return best


def place_blocks_safe(editor: Editor, positions: list[tuple[int, int, int]], block: Block) -> None:
    if not positions:
        return
    try:
        editor.placeBlock(positions, block)
    except Exception as e:
        log(f"Batch placement failed: {e}")
        for pos in positions:
            try:
                editor.placeBlock(pos, block)
            except Exception:
                pass


def prepare_emergency_building_site(editor, buildArea, heightmap, candidate) -> bool:
    x, z, gy, size = candidate.x, candidate.z, candidate.ground_y, candidate.size
    half = size // 2
    fill = [] ; surface = [] ; clear = []
    for px in range(x - half, x + half + 1):
        for pz in range(z - half, z + half + 1):
            if px < 0 or pz < 0 or px >= heightmap.shape[0] or pz >= heightmap.shape[1]:
                continue
            top = int(round(heightmap[px, pz])) - 1
            if top < gy:
                if gy - top > EMERGENCY_ABSOLUTE_MAX_TERRAIN_CUT:
                    return False
                for py in range(top + 1, gy):
                    fill.append(local_position_to_global(buildArea, px, py, pz))
            elif top > gy:
                if top - gy > EMERGENCY_ABSOLUTE_MAX_TERRAIN_CUT:
                    return False
                for py in range(gy + 1, top + 1):
                    clear.append(local_position_to_global(buildArea, px, py, pz))
            surface.append(local_position_to_global(buildArea, px, gy, pz))
            for py in range(gy + 1, gy + EMERGENCY_CLEARANCE_HEIGHT + 1):
                clear.append(local_position_to_global(buildArea, px, py, pz))
    place_blocks_safe(editor, fill, EMERGENCY_FILL_BLOCK)
    place_blocks_safe(editor, clear, Block("minecraft:air"))
    place_blocks_safe(editor, surface, EMERGENCY_SURFACE_BLOCK)
    return True


def remove_road_overlap_with_building(road_cells: set[tuple[int, int]],
                                      candidate: BuildingCandidate) -> set[tuple[int, int]]:
    protected = set(road_cells)
    for cell in building_footprint_cells(candidate, EMERGENCY_ROAD_BUFFER):
        protected.discard(cell)
    return protected


def place_guaranteed_building(editor, buildArea, heightmap, city_center,
                              winning_network, house_generator):
    if house_generator is None:
        return False, None, winning_network.road_cells
    road_field = build_road_field(winning_network.road_cells, heightmap.shape)
    cand = choose_emergency_building_site(heightmap, city_center, road_field, winning_network.road_cells)
    if cand is None:
        return False, None, winning_network.road_cells
    log(f"Emergency site at ({cand.x}, {cand.z}) Y={cand.ground_y}")
    if not prepare_emergency_building_site(editor, buildArea, heightmap, cand):
        return False, None, winning_network.road_cells
    if not place_house(editor, buildArea, cand, house_generator):
        return False, None, winning_network.road_cells
    modified = remove_road_overlap_with_building(winning_network.road_cells, cand)
    return True, cand, modified


# =============================================================================
# ACCESSORIES
# =============================================================================

def nearest_road_cell(x: int, z: int, road_cells: set[tuple[int, int]], max_dist: int) -> Optional[tuple[int, int]]:
    best = None; best_d = float('inf')
    for rx, rz in road_cells:
        d = abs(rx - x) + abs(rz - z)
        if d < best_d and d <= max_dist:
            best = (rx, rz); best_d = d
    return best


def bresenham_2d(x0, z0, x1, z1) -> list[tuple[int, int]]:
    cells = []
    dx = abs(x1 - x0); dz = abs(z1 - z0)
    sx = 1 if x0 < x1 else -1
    sz = 1 if z0 < z1 else -1
    err = dx - dz
    x, z = x0, z0
    while True:
        cells.append((x, z))
        if x == x1 and z == z1:
            break
        e2 = 2 * err
        if e2 > -dz:
            err -= dz; x += sx
        if e2 < dx:
            err += dx; z += sz
    return cells


def choose_building_path_start(candidate: BuildingCandidate, road_cell: tuple[int, int]) -> tuple[int, int]:
    half = candidate.size // 2
    dx = road_cell[0] - candidate.x
    dz = road_cell[1] - candidate.z
    if abs(dx) > abs(dz):
        return (candidate.x + (half if dx > 0 else -half), candidate.z)
    else:
        return (candidate.x, candidate.z + (half if dz > 0 else -half))


def generate_building_footpaths(buildings: list[BuildingCandidate], road_cells: set[tuple[int, int]],
                                terrain: TerrainAnalysis) -> set[tuple[int, int]]:
    if not ENABLE_FOOTPATHS:
        return set()
    path_cells = set()
    for b in buildings:
        rc = nearest_road_cell(b.x, b.z, road_cells, FOOTPATH_MAX_LENGTH)
        if rc is None:
            continue
        start = choose_building_path_start(b, rc)
        line = bresenham_2d(start[0], start[1], rc[0], rc[1])
        footprint = building_footprint_cells(b, 0)
        for x, z in line:
            if (x, z) in footprint or (x, z) in road_cells:
                continue
            if 0 <= x < terrain.elevation.shape[0] and 0 <= z < terrain.elevation.shape[1]:
                path_cells.add((x, z))
    return path_cells


def place_footpaths(editor, buildArea, terrain, path_cells):
    if not path_cells:
        return
    positions = []
    for x, z in path_cells:
        if 0 <= x < terrain.elevation.shape[0] and 0 <= z < terrain.elevation.shape[1]:
            y = max(SEA_LEVEL, int(round(terrain.elevation[x, z])) - 1)
            positions.append(local_position_to_global(buildArea, x, y, z))
    log(f"Placing {len(positions)} footpath blocks...")
    place_blocks_safe(editor, positions, FOOTPATH_BLOCK)


def select_lighting_cells(road_cells, terrain, building_cells):
    if not ENABLE_ROAD_LIGHTING or not road_cells:
        return []
    ordered = sorted(road_cells, key=lambda p: (p[0], p[1]))
    selected = []
    last_x, last_z = None, None
    for x, z in ordered:
        if (x, z) in building_cells:
            continue
        if x < 0 or z < 0 or x >= terrain.elevation.shape[0] or z >= terrain.elevation.shape[1]:
            continue
        if last_x is not None and distance_2d(x, z, last_x, last_z) < LIGHT_SPACING:
            continue
        selected.append((x, z))
        last_x, last_z = x, z
    return selected


def place_road_lighting(editor, buildArea, terrain, road_cells, buildings):
    if not ENABLE_ROAD_LIGHTING:
        return
    building_cells = set()
    for b in buildings:
        building_cells.update(building_footprint_cells(b, 1))
    light_cells = select_lighting_cells(road_cells, terrain, building_cells)
    positions = []
    for x, z in light_cells:
        y = max(SEA_LEVEL, int(round(terrain.elevation[x, z])))
        positions.append(local_position_to_global(buildArea, x, y, z))
    log(f"Placing {len(positions)} road lights...")
    place_blocks_safe(editor, positions, LIGHT_BLOCK)


def generate_retaining_walls(terrain, road_cells):
    if not ENABLE_RETAINING_WALLS:
        return []
    walls = []
    for x, z in road_cells:
        if x < 1 or z < 1 or x >= terrain.elevation.shape[0]-1 or z >= terrain.elevation.shape[1]-1:
            continue
        cur = terrain.elevation[x, z]
        neigh = (terrain.elevation[x-1, z], terrain.elevation[x+1, z],
                 terrain.elevation[x, z-1], terrain.elevation[x, z+1])
        max_diff = max(abs(cur - n) for n in neigh)
        if max_diff < RETAINING_WALL_SLOPE_THRESHOLD:
            continue
        h = int(min(RETAINING_WALL_MAX_HEIGHT, max(1, round(max_diff))))
        gy = int(round(cur)) - 1
        for dy in range(1, h+1):
            walls.append((x, gy + dy, z))
    return walls


def place_retaining_walls(editor, buildArea, walls):
    if not walls:
        return
    positions = [local_position_to_global(buildArea, x, y, z) for x, y, z in walls]
    log(f"Placing {len(positions)} retaining-wall blocks...")
    place_blocks_safe(editor, positions, RETAINING_WALL_BLOCK)


def select_story_locations(terrain, city_center, road_cells, seed):
    if not ENABLE_ENVIRONMENTAL_STORYTELLING:
        return []
    rng = random.Random(seed + 987654)
    candidates = []
    h, w = terrain.elevation.shape
    for x in range(2, h-2, 3):
        for z in range(2, w-2, 3):
            tclass = str(terrain.terrain_class[x, z])
            if tclass not in ("ridge","valley","waterfront","plain"):
                continue
            if (x, z) in road_cells:
                continue
            cd = distance_2d(x, z, city_center[0], city_center[1])
            if cd < 25:
                continue
            score = cd * 0.01 + terrain.suitability[x, z] + rng.random() * 0.35
            candidates.append((score, x, z))
    candidates.sort(reverse=True)
    selected = []
    for _, x, z in candidates:
        if any(distance_2d(x, z, sx, sz) < 14 for sx, sz in selected):
            continue
        selected.append((x, z))
        if len(selected) >= MAX_STORY_ELEMENTS:
            break
    return selected


def place_environmental_storytelling(editor, buildArea, terrain, locations, seed):
    if not locations:
        return
    rng = random.Random(seed + 1234567)
    positions = []
    for x, z in locations:
        if x < 0 or z < 0 or x >= terrain.elevation.shape[0] or z >= terrain.elevation.shape[1]:
            continue
        base_y = max(SEA_LEVEL, int(round(terrain.elevation[x, z])) - 1)
        radius = rng.choice([1,1,2])
        for dx in range(-radius, radius+1):
            for dz in range(-radius, radius+1):
                if dx*dx + dz*dz > radius*radius:
                    continue
                if rng.random() < 0.20:
                    continue
                px, pz = x+dx, z+dz
                if px < 0 or pz < 0 or px >= terrain.elevation.shape[0] or pz >= terrain.elevation.shape[1]:
                    continue
                height = rng.choice([1,1,2])
                for dy in range(height):
                    block = rng.choice(RUIN_VARIANTS)
                    positions.append(local_position_to_global(buildArea, px, base_y+dy, pz))
    place_blocks_safe(editor, positions, RUIN_BLOCK)


def road_ground_y(terrain, x, z):
    return max(SEA_LEVEL, int(round(terrain.elevation[x, z])) - 1)


def place_road_blocks(editor, buildArea, terrain, road_cells):
    positions = []
    h, w = terrain.elevation.shape
    for x, z in road_cells:
        if 0 <= x < h and 0 <= z < w:
            positions.append(local_position_to_global(buildArea, x, road_ground_y(terrain, x, z), z))
    log(f"Placing {len(positions)} road blocks...")
    place_blocks_safe(editor, positions, ROAD_BLOCK)


def choose_building_orientation(candidate_x, candidate_z, road_field: RoadField) -> str:
    rx = int(road_field.nearest_x[candidate_x, candidate_z])
    rz = int(road_field.nearest_z[candidate_x, candidate_z])
    dx = rx - candidate_x
    dz = rz - candidate_z
    if abs(dx) > abs(dz):
        return "east" if dx > 0 else "west"
    else:
        return "south" if dz > 0 else "north"


# =============================================================================
# WORLD SLICE
# =============================================================================

def load_world_slice(editor: Editor, buildArea: Box):
    rect = Rect(ivec2(int(buildArea.offset.x), int(buildArea.offset.z)),
                ivec2(int(buildArea.size.x), int(buildArea.size.z)))
    return editor.loadWorldSlice(rect)


def apply_coordinate_override(heightmap: np.ndarray, buildArea: Box) -> np.ndarray:
    return heightmap


# =============================================================================
# MAIN GENERATION PIPELINE (INTEGRATED 3D ROAD VERSION)
# =============================================================================

def generate_settlement(editor: Editor, buildArea: Box, seed: Optional[int] = None) -> None:
    if seed is None:
        seed = random.randrange(0, 2**31 - 1)
    log("=" * 70)
    log("GDMC SETTLEMENT GENERATION (3D Road Pipeline) – High Apartment Frequency")
    log("=" * 70)
    log(f"Seed: {seed}")

    # Load world
    t0 = time.time()
    log("Loading world slice...")
    worldSlice = load_world_slice(editor, buildArea)
    heightmap = get_heightmap(worldSlice)
    heightmap = apply_coordinate_override(heightmap, buildArea)
    log(f"Heightmap: {heightmap.shape[0]} x {heightmap.shape[1]}, load time {time.time()-t0:.1f}s")

    # Terrain analysis
    t0 = time.time()
    log("Terrain analysis...")
    terrain = analyze_terrain(heightmap)
    terrain_classes, counts = np.unique(terrain.terrain_class, return_counts=True)
    for cls, cnt in zip(terrain_classes, counts):
        log(f"  {cls}: {int(cnt)} cells")
    log(f"Analysis time: {time.time()-t0:.1f}s")

    # Domain & center
    domain = build_settlement_domain(terrain)
    city_center = choose_city_center(terrain, domain)
    log(f"City center: ({city_center[0]}, {city_center[1]})")

    # --- 1. Initial building sites (raw terrain) ---
    log("Generating initial building sites (raw terrain)...")
    house_sites, apartment_sites = generate_building_sites(terrain)
    log(f"Initial house sites: {len(house_sites)}, Apartment sites: {len(apartment_sites)}")

    # --- 2. Load generators ---
    log("Loading building generators...")
    house_gen, apt_gen = load_building_generators()
    if house_gen is None:
        log("WARNING: house generator not found")
    if apt_gen is None:
        log("WARNING: apartment generator not found")

    # --- 3. Generate 3D roads (this physically carves the terrain) ---
    t0 = time.time()
    log("Generating 3D road network...")
    road_cells, adjusted_heightmap, swath_map = generate_3d_road_network(
        editor, buildArea, terrain, city_center,
        house_sites, apartment_sites, domain, seed
    )
    log(f"3D road generation time: {time.time()-t0:.1f}s")
    log(f"Road cells: {len(road_cells)}")

    if not road_cells:
        log("WARNING: No road cells generated. Skipping building placement.")
        return

    # --- 4. Temporarily override terrain elevation with flattened roads ---
    original_elevation = terrain.elevation
    terrain.elevation = adjusted_heightmap

    # --- 5. Regenerate building sites on the adjusted (flattened) terrain ---
    log("Regenerating building sites on flattened road terrain...")
    adj_house_sites, adj_apartment_sites = generate_building_sites(terrain)
    log(f"Adjusted house sites: {len(adj_house_sites)}, Apartment sites: {len(adj_apartment_sites)}")

    # --- 6. Build road distance field and run organic growth ---
    road_field = build_road_field(road_cells, adjusted_heightmap.shape)
    log("Running organic growth on adjusted terrain...")
    houses, apartments = grow_settlement(
        adj_house_sites, adj_apartment_sites, terrain, city_center,
        road_field, road_cells, seed,
        max_buildings=GROWTH_MAX_BUILDINGS_EVAL
    )
    log(f"Growth produced: {len(houses)} houses, {len(apartments)} apartments")

    # --- 7. Place buildings (using the grown candidates) ---
    log("Placing buildings...")
    placed_h, placed_a = place_selected_buildings(editor, buildArea, houses, apartments, house_gen, apt_gen)
    try:
        editor.flushBuffer()
    except Exception:
        pass
    log(f"Placed houses: {placed_h}, apartments: {placed_a}")

    # --- 8. All buildings (for accessories) ---
    all_buildings = list(houses) + list(apartments)

    # --- 9. Footpaths (use adjusted heightmap for smooth connection) ---
    path_cells = generate_building_footpaths(all_buildings, road_cells, terrain)
    if path_cells:
        place_footpaths(editor, buildArea, terrain, path_cells)

    # --- 10. Lighting (use adjusted heightmap so lanterns sit on the flat road) ---
    place_road_lighting(editor, buildArea, terrain, road_cells, all_buildings)

    # --- 11. Restore original elevation for storytelling (ridges/valleys) and retaining walls ---
    terrain.elevation = original_elevation

    # --- 12. Retaining walls (optional extra coverage on natural slopes) ---
    walls = generate_retaining_walls(terrain, road_cells)
    if walls:
        place_retaining_walls(editor, buildArea, walls)

    # --- 13. Storytelling ---
    try:
        editor.flushBuffer()
    except Exception:
        pass
    story_locations = select_story_locations(terrain, city_center, road_cells, seed)
    place_environmental_storytelling(editor, buildArea, terrain, story_locations, seed)

    # --- 14. Final flush ---
    try:
        editor.flushBuffer()
    except Exception:
        pass

    # --- 15. Report ---
    total = placed_h + placed_a
    log("=" * 70)
    log("SETTLEMENT GENERATION COMPLETE")
    log(f"Buildings: {total} (houses: {placed_h}, apartments: {placed_a})")
    log(f"Road cells: {len(road_cells)}")
    log(f"Footpath cells: {len(path_cells)}")
    log(f"Retaining-wall blocks: {len(walls)}")
    log(f"Story locations: {len(story_locations)}")
    if total == 0:
        log("WARNING: No buildings were placed.")


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def main():
    editor = Editor(buffering=True)
    buildArea = editor.getBuildArea()
    if buildArea is None:
        print("ERROR: No build area available.")
        sys.exit(1)
    print(f"Build area: offset=({buildArea.offset.x}, {buildArea.offset.y}, {buildArea.offset.z}), size=({buildArea.size.x}, {buildArea.size.y}, {buildArea.size.z})")
    generate_settlement(editor, buildArea)


if __name__ == "__main__":
    main()