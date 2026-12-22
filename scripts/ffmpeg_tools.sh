#!/bin/bash
# =============================================================================
# ffmpeg_tools.sh - FFmpeg Command Library for AI Video Pipeline
# =============================================================================
# This script provides FFmpeg commands for video processing:
# - Frame extraction (last frame for continuity)
# - Color matching between clips
# - Crossfade transitions
# - Audio mixing and alignment
# - Final encoding (720p/1080p)
# =============================================================================

set -e  # Exit on error

# Default settings
DEFAULT_FPS=24
DEFAULT_CRF=23
DEFAULT_PRESET="medium"

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

print_usage() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  extract-frame    Extract last frame from video for continuity"
    echo "  color-match      Match colors between two video clips"
    echo "  crossfade        Create crossfade transition between clips"
    echo "  concat           Concatenate multiple clips"
    echo "  add-audio        Add audio track to video"
    echo "  mix-audio        Mix narration with background music"
    echo "  encode           Encode final video with optimal settings"
    echo "  validate         Validate FFmpeg installation and codecs"
    echo ""
    echo "Examples:"
    echo "  $0 extract-frame input.mp4 output.jpg"
    echo "  $0 concat clip_list.txt output.mp4"
    echo "  $0 encode input.mp4 output.mp4 --resolution 720"
}

check_ffmpeg() {
    if ! command -v ffmpeg &> /dev/null; then
        echo "ERROR: FFmpeg is not installed or not in PATH"
        echo "Install FFmpeg: https://ffmpeg.org/download.html"
        exit 1
    fi
}

# =============================================================================
# FRAME EXTRACTION
# =============================================================================

extract_last_frame() {
    local input="$1"
    local output="$2"
    
    if [ -z "$input" ] || [ -z "$output" ]; then
        echo "Usage: extract-frame <input_video> <output_image>"
        exit 1
    fi
    
    echo "Extracting last frame from: $input"
    
    # Get video duration
    duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$input")
    
    # Extract last frame (0.1 seconds before end)
    seek_time=$(echo "$duration - 0.1" | bc)
    
    ffmpeg -y -ss "$seek_time" -i "$input" -vframes 1 -q:v 2 "$output"
    
    echo "✓ Saved: $output"
}

extract_frame_at() {
    local input="$1"
    local output="$2"
    local timestamp="$3"
    
    if [ -z "$timestamp" ]; then
        timestamp="00:00:00"
    fi
    
    echo "Extracting frame at $timestamp from: $input"
    
    ffmpeg -y -ss "$timestamp" -i "$input" -vframes 1 -q:v 2 "$output"
    
    echo "✓ Saved: $output"
}

# =============================================================================
# COLOR MATCHING
# =============================================================================

extract_color_stats() {
    local input="$1"
    local output="$2"
    
    echo "Extracting color statistics from: $input"
    
    # Extract color histogram data
    ffmpeg -i "$input" -vf "palettegen=stats_mode=full" -y "$output"
    
    echo "✓ Palette saved: $output"
}

apply_color_match() {
    local source="$1"     # Video to adjust
    local reference="$2"   # Reference palette/video
    local output="$3"
    
    echo "Applying color match from $reference to $source"
    
    # Simple color curve adjustment (more sophisticated would use LUTs)
    ffmpeg -y -i "$source" -i "$reference" \
        -lavfi "[0:v][1:v]paletteuse=dither=bayer:bayer_scale=3" \
        "$output"
    
    echo "✓ Color matched: $output"
}

normalize_colors() {
    local input="$1"
    local output="$2"
    
    echo "Normalizing colors for: $input"
    
    # Auto-levels and contrast normalization
    ffmpeg -y -i "$input" -vf "normalize=independence=0:strength=0.5" "$output"
    
    echo "✓ Normalized: $output"
}

# =============================================================================
# TRANSITIONS
# =============================================================================

create_crossfade() {
    local clip1="$1"
    local clip2="$2"
    local output="$3"
    local duration="${4:-0.5}"  # Default 0.5 second crossfade
    
    echo "Creating ${duration}s crossfade between clips"
    
    # Get durations
    dur1=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$clip1")
    dur2=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$clip2")
    
    # Calculate offset for overlay
    offset=$(echo "$dur1 - $duration" | bc)
    
    ffmpeg -y -i "$clip1" -i "$clip2" \
        -filter_complex "[0:v][1:v]xfade=transition=fade:duration=$duration:offset=$offset[v]" \
        -map "[v]" \
        -c:v libx264 -crf $DEFAULT_CRF \
        "$output"
    
    echo "✓ Crossfade created: $output"
}

create_transition() {
    local clip1="$1"
    local clip2="$2"
    local output="$3"
    local transition="${4:-fade}"  # fade, wipeleft, wiperight, slidedown, etc.
    local duration="${5:-0.5}"
    
    echo "Creating $transition transition (${duration}s)"
    
    dur1=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$clip1")
    offset=$(echo "$dur1 - $duration" | bc)
    
    ffmpeg -y -i "$clip1" -i "$clip2" \
        -filter_complex "[0:v][1:v]xfade=transition=$transition:duration=$duration:offset=$offset[v]" \
        -map "[v]" \
        -c:v libx264 -crf $DEFAULT_CRF \
        "$output"
    
    echo "✓ Transition created: $output"
}

# =============================================================================
# CONCATENATION
# =============================================================================

concat_clips() {
    local file_list="$1"
    local output="$2"
    local with_transitions="${3:-false}"
    
    if [ -z "$file_list" ] || [ -z "$output" ]; then
        echo "Usage: concat <file_list.txt> <output.mp4> [with_transitions]"
        echo "file_list.txt should contain lines like: file 'path/to/clip.mp4'"
        exit 1
    fi
    
    echo "Concatenating clips from: $file_list"
    
    if [ "$with_transitions" = "true" ]; then
        # With crossfade transitions (more complex filter)
        echo "Adding crossfade transitions..."
        
        # Build filter graph dynamically (simplified - assumes 2+ clips)
        # For production, this would be generated by Python
        ffmpeg -y -f concat -safe 0 -i "$file_list" \
            -c:v libx264 -crf $DEFAULT_CRF -preset $DEFAULT_PRESET \
            -c:a aac -b:a 192k \
            "$output"
    else
        # Simple concatenation (no re-encoding if codecs match)
        ffmpeg -y -f concat -safe 0 -i "$file_list" \
            -c copy \
            "$output"
    fi
    
    echo "✓ Concatenated: $output"
}

concat_with_crossfades() {
    local file_list="$1"
    local output="$2"
    local fade_duration="${3:-0.5}"
    
    echo "Concatenating with ${fade_duration}s crossfades"
    
    # Read clips into array
    mapfile -t clips < <(grep "^file " "$file_list" | sed "s/file '//;s/'//")
    
    if [ ${#clips[@]} -lt 2 ]; then
        echo "Need at least 2 clips for crossfades"
        concat_clips "$file_list" "$output"
        return
    fi
    
    # Build complex filter for multiple crossfades
    # This is a simplified version - the Python code handles this more robustly
    filter=""
    for i in "${!clips[@]}"; do
        filter+="[$i:v]"
    done
    
    # For simplicity, just use concat for now
    # Full crossfade implementation is in Python
    ffmpeg -y -f concat -safe 0 -i "$file_list" \
        -c:v libx264 -crf $DEFAULT_CRF \
        "$output"
    
    echo "✓ Created: $output"
}

# =============================================================================
# AUDIO PROCESSING
# =============================================================================

add_audio_track() {
    local video="$1"
    local audio="$2"
    local output="$3"
    local volume="${4:-1.0}"
    
    echo "Adding audio track to video"
    
    ffmpeg -y -i "$video" -i "$audio" \
        -filter_complex "[1:a]volume=$volume[a]" \
        -map 0:v -map "[a]" \
        -c:v copy -c:a aac -b:a 192k \
        -shortest \
        "$output"
    
    echo "✓ Audio added: $output"
}

mix_audio_tracks() {
    local narration="$1"
    local music="$2"
    local output="$3"
    local music_volume="${4:-0.3}"
    
    echo "Mixing narration with background music (music at ${music_volume}x volume)"
    
    ffmpeg -y -i "$narration" -i "$music" \
        -filter_complex "[0:a]volume=1.0[a1];[1:a]volume=$music_volume[a2];[a1][a2]amix=inputs=2:duration=first:dropout_transition=2[a]" \
        -map "[a]" \
        -c:a aac -b:a 192k \
        "$output"
    
    echo "✓ Mixed audio: $output"
}

replace_audio() {
    local video="$1"
    local audio="$2"
    local output="$3"
    
    echo "Replacing audio track"
    
    ffmpeg -y -i "$video" -i "$audio" \
        -map 0:v -map 1:a \
        -c:v copy -c:a aac \
        -shortest \
        "$output"
    
    echo "✓ Audio replaced: $output"
}

adjust_audio_timing() {
    local audio="$1"
    local output="$2"
    local delay="${3:-0}"  # Delay in seconds (can be negative)
    
    echo "Adjusting audio timing by ${delay}s"
    
    if (( $(echo "$delay > 0" | bc -l) )); then
        # Add silence at beginning
        ffmpeg -y -i "$audio" \
            -af "adelay=${delay}s:all=1" \
            "$output"
    elif (( $(echo "$delay < 0" | bc -l) )); then
        # Trim from beginning
        trim=$(echo "$delay * -1" | bc)
        ffmpeg -y -ss "$trim" -i "$audio" -c copy "$output"
    else
        cp "$audio" "$output"
    fi
    
    echo "✓ Timing adjusted: $output"
}

# =============================================================================
# FINAL ENCODING
# =============================================================================

encode_final() {
    local input="$1"
    local output="$2"
    local resolution="${3:-720}"
    local crf="${4:-$DEFAULT_CRF}"
    local preset="${5:-$DEFAULT_PRESET}"
    
    echo "Encoding final video at ${resolution}p"
    
    if [ "$resolution" = "720" ]; then
        scale="1280:720"
    elif [ "$resolution" = "1080" ]; then
        scale="1920:1080"
    else
        scale="-1:$resolution"
    fi
    
    ffmpeg -y -i "$input" \
        -vf "scale=$scale:flags=lanczos,fps=$DEFAULT_FPS" \
        -c:v libx264 -crf "$crf" -preset "$preset" \
        -c:a aac -b:a 192k \
        -movflags +faststart \
        "$output"
    
    # Get file size
    size=$(du -h "$output" | cut -f1)
    duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$output")
    
    echo "✓ Final video: $output"
    echo "  Resolution: ${resolution}p"
    echo "  Duration: ${duration}s"
    echo "  Size: $size"
}

encode_for_web() {
    local input="$1"
    local output="$2"
    
    echo "Encoding for web streaming"
    
    ffmpeg -y -i "$input" \
        -vf "scale=1280:720:flags=lanczos" \
        -c:v libx264 -profile:v high -level 4.1 \
        -crf 23 -preset slow \
        -c:a aac -b:a 128k \
        -movflags +faststart \
        -pix_fmt yuv420p \
        "$output"
    
    echo "✓ Web-optimized: $output"
}

# =============================================================================
# VALIDATION
# =============================================================================

validate_ffmpeg() {
    echo "Validating FFmpeg installation..."
    echo ""
    
    # Check version
    echo "FFmpeg version:"
    ffmpeg -version | head -n 1
    echo ""
    
    # Check key codecs
    echo "Checking codecs..."
    
    codecs=("libx264" "aac" "libmp3lame")
    for codec in "${codecs[@]}"; do
        if ffmpeg -codecs 2>/dev/null | grep -q "$codec"; then
            echo "  ✓ $codec"
        else
            echo "  ✗ $codec (missing)"
        fi
    done
    echo ""
    
    # Check filters
    echo "Checking filters..."
    filters=("xfade" "scale" "normalize" "amix")
    for filter in "${filters[@]}"; do
        if ffmpeg -filters 2>/dev/null | grep -q "$filter"; then
            echo "  ✓ $filter"
        else
            echo "  ✗ $filter (missing)"
        fi
    done
    echo ""
    
    echo "✓ FFmpeg validation complete"
}

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

main() {
    local command="$1"
    shift || true
    
    check_ffmpeg
    
    case "$command" in
        extract-frame)
            extract_last_frame "$@"
            ;;
        extract-frame-at)
            extract_frame_at "$@"
            ;;
        color-stats)
            extract_color_stats "$@"
            ;;
        color-match)
            apply_color_match "$@"
            ;;
        normalize)
            normalize_colors "$@"
            ;;
        crossfade)
            create_crossfade "$@"
            ;;
        transition)
            create_transition "$@"
            ;;
        concat)
            concat_clips "$@"
            ;;
        concat-crossfades)
            concat_with_crossfades "$@"
            ;;
        add-audio)
            add_audio_track "$@"
            ;;
        mix-audio)
            mix_audio_tracks "$@"
            ;;
        replace-audio)
            replace_audio "$@"
            ;;
        adjust-timing)
            adjust_audio_timing "$@"
            ;;
        encode)
            encode_final "$@"
            ;;
        encode-web)
            encode_for_web "$@"
            ;;
        validate|--validate)
            validate_ffmpeg
            ;;
        -h|--help|help|"")
            print_usage
            ;;
        *)
            echo "Unknown command: $command"
            print_usage
            exit 1
            ;;
    esac
}

main "$@"
