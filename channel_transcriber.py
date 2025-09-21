#!/usr/bin/env python3
import yt_dlp
import whisper
from youtube_transcript_api import YouTubeTranscriptApi
import os
import json
import argparse
import logging
import sys
from pathlib import Path
from tqdm import tqdm
import time
import torch
import signal
from contextlib import contextmanager

@contextmanager
def timeout_handler(seconds):
    """Context manager to handle timeouts"""
    def timeout_signal(signum, frame):
        raise TimeoutError(f"Operation timed out after {seconds} seconds")

    old_handler = signal.signal(signal.SIGALRM, timeout_signal)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

def get_channel_videos(channel_url):
    """Extract all video URLs from channel"""
    # Try to get the channel's videos playlist
    if '@' in channel_url:
        # Handle @username format by trying to get uploads playlist
        uploads_url = f"{channel_url}/videos"
    else:
        uploads_url = channel_url
    
    ydl_opts = {
        'quiet': True,
        'extract_flat': True,
        'playlistend': None
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            logging.info(f"Extracting videos from channel: {channel_url}")
            info = ydl.extract_info(uploads_url, download=False)
            
            if info and 'entries' in info:
                videos = []
                for entry in info['entries']:
                    if entry and entry.get('_type') != 'playlist':
                        if 'url' in entry:
                            videos.append(entry['url'])
                        elif 'id' in entry:
                            videos.append(f"https://www.youtube.com/watch?v={entry['id']}")
                        elif 'webpage_url' in entry:
                            videos.append(entry['webpage_url'])
                logging.info(f"Found {len(videos)} videos")
                return videos
            else:
                logging.warning("No entries found, trying alternative method")
                # Fallback: try to extract channel info and get uploads playlist
                info = ydl.extract_info(channel_url, download=False)
                if info and 'channel_id' in info:
                    uploads_playlist_url = f"https://www.youtube.com/playlist?list=UU{info['channel_id'][2:]}"
                    logging.info(f"Trying uploads playlist: {uploads_playlist_url}")
                    playlist_info = ydl.extract_info(uploads_playlist_url, download=False)
                    if playlist_info and 'entries' in playlist_info:
                        videos = []
                        for entry in playlist_info['entries']:
                            if entry:
                                if 'url' in entry:
                                    videos.append(entry['url'])
                                elif 'id' in entry:
                                    videos.append(f"https://www.youtube.com/watch?v={entry['id']}")
                        logging.info(f"Found {len(videos)} videos in uploads playlist")
                        return videos
                
                logging.error("Could not find any videos")
                return []
                
    except Exception as e:
        logging.error(f"Failed to extract videos from channel: {e}")
        sys.exit(1)

def get_existing_transcript(video_id):
    """Try to get existing YouTube captions first"""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = ' '.join([item['text'] for item in transcript])
        logging.debug(f"Found existing transcript for {video_id}")
        return text
    except Exception as e:
        logging.debug(f"No existing transcript for {video_id}: {e}")
        return None

def extract_video_id(video_url):
    """Extract video ID from various YouTube URL formats"""
    if 'watch?v=' in video_url:
        return video_url.split('watch?v=')[1].split('&')[0]
    elif 'youtu.be/' in video_url:
        return video_url.split('youtu.be/')[1].split('?')[0]
    elif '/watch/' in video_url:
        return video_url.split('/watch/')[1].split('?')[0]
    else:
        return video_url.split('/')[-1]

def get_optimal_device(force_gpu=False, force_cpu=False):
    """Detect and return the best available device for Whisper"""
    if force_cpu:
        logging.info("Forced CPU usage")
        return "cpu"

    if force_gpu and not torch.cuda.is_available():
        logging.error("GPU forced but CUDA not available!")
        sys.exit(1)

    if torch.cuda.is_available() and not force_cpu:
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logging.info(f"Using GPU: {gpu_name} ({vram_gb:.1f}GB VRAM)")
        return device
    else:
        logging.info("CUDA not available, using CPU")
        return "cpu"

def load_whisper_model(model_size, device):
    """Load Whisper model once and return it"""
    logging.info(f"Loading Whisper model '{model_size}' on {device}")
    if device == "cuda":
        # Use FP16 for GPU to save memory and increase speed
        model = whisper.load_model(model_size, device=device)
        logging.info("Model loaded with GPU acceleration")
    else:
        model = whisper.load_model(model_size, device=device)
        logging.info("Model loaded on CPU")
    return model

def transcribe_video(video_url, output_dir, model, device, timeout_seconds=600):
    """Download audio and transcribe if no existing captions"""
    video_id = extract_video_id(video_url)

    existing_transcript = get_existing_transcript(video_id)
    if existing_transcript:
        return existing_transcript, True

    logging.info(f"No existing transcript found for {video_id}, using Whisper")

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': f'{output_dir}/temp_audio_{video_id}.%(ext)s',
        'quiet': True
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        audio_files = list(Path(output_dir).glob(f"temp_audio_{video_id}.*"))
        if not audio_files:
            raise Exception("Audio file not found after download")

        audio_file = audio_files[0]

        # Use GPU-optimized transcription options
        transcribe_options = {
            "fp16": device == "cuda",  # Use FP16 on GPU for speed
            "verbose": False,
        }

        # Add timeout for transcription
        try:
            if timeout_seconds > 0:
                with timeout_handler(timeout_seconds):
                    result = model.transcribe(str(audio_file), **transcribe_options)
            else:
                result = model.transcribe(str(audio_file), **transcribe_options)
        except TimeoutError as e:
            logging.warning(f"Transcription timed out for {video_id}: {e}")
            os.remove(audio_file)
            raise e

        os.remove(audio_file)

        return result['text'], False

    except Exception as e:
        audio_files = list(Path(output_dir).glob(f"temp_audio_{video_id}.*"))
        for f in audio_files:
            try:
                os.remove(f)
            except:
                pass
        raise e

def get_video_metadata(video_url):
    """Get video title and other metadata"""
    ydl_opts = {
        'quiet': True,
        'no_warnings': True
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            return {
                'title': info.get('title', 'Unknown'),
                'upload_date': info.get('upload_date', 'Unknown'),
                'duration': info.get('duration', 0)
            }
    except:
        return {'title': 'Unknown', 'upload_date': 'Unknown', 'duration': 0}

def main():
    parser = argparse.ArgumentParser(description='Download transcripts from YouTube channels')
    parser.add_argument('channel_url', help='YouTube channel URL')
    parser.add_argument('-o', '--output', default='transcripts', help='Output directory (default: transcripts)')
    parser.add_argument('-m', '--model', default='base', choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Whisper model size (default: base)')
    parser.add_argument('-f', '--format', default='txt', choices=['txt', 'json'],
                       help='Output format (default: txt)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Verbose logging')
    parser.add_argument('--resume', action='store_true', help='Skip already processed videos')
    parser.add_argument('--limit', type=int, help='Limit number of videos to process')
    parser.add_argument('--gpu', action='store_true', help='Force GPU usage (exit if CUDA unavailable)')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    parser.add_argument('--timeout', type=int, default=600, help='Timeout per video in seconds (default: 600)')
    parser.add_argument('--batch-size', type=int, default=1, help='Number of videos to process in parallel (experimental)')
    parser.add_argument('--skip-long', type=int, help='Skip videos longer than N seconds')

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('transcriber.log'),
            logging.StreamHandler()
        ]
    )

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # Initialize GPU and model once
    device = get_optimal_device(force_gpu=args.gpu, force_cpu=args.cpu)
    model = load_whisper_model(args.model, device)

    videos = get_channel_videos(args.channel_url)

    if args.limit:
        videos = videos[:args.limit]

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    progress_bar = tqdm(videos, desc="Processing videos")

    for video_url in progress_bar:
        video_id = extract_video_id(video_url)

        output_file = output_dir / f"{video_id}.{args.format}"

        if args.resume and output_file.exists():
            skipped_count += 1
            progress_bar.set_postfix(processed=processed_count, skipped=skipped_count, failed=failed_count)
            continue

        try:
            metadata = get_video_metadata(video_url)
            progress_bar.set_description(f"Processing: {metadata['title'][:50]}...")

            # Skip videos that are too long
            if args.skip_long and metadata['duration'] > args.skip_long:
                logging.info(f"Skipping {video_id} - too long ({metadata['duration']}s > {args.skip_long}s)")
                skipped_count += 1
                progress_bar.set_postfix(processed=processed_count, skipped=skipped_count, failed=failed_count)
                continue

            transcript, used_existing = transcribe_video(video_url, str(output_dir), model, device, args.timeout)

            if args.format == 'json':
                data = {
                    'video_id': video_id,
                    'video_url': video_url,
                    'title': metadata['title'],
                    'upload_date': metadata['upload_date'],
                    'duration': metadata['duration'],
                    'transcript': transcript,
                    'source': 'youtube_captions' if used_existing else 'whisper'
                }
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                with open(output_file, 'w', encoding='utf-8') as f:
                    f.write(f"Title: {metadata['title']}\n")
                    f.write(f"Video ID: {video_id}\n")
                    f.write(f"URL: {video_url}\n")
                    f.write(f"Upload Date: {metadata['upload_date']}\n")
                    f.write(f"Duration: {metadata['duration']} seconds\n")
                    f.write(f"Source: {'YouTube Captions' if used_existing else 'Whisper'}\n")
                    f.write("\n" + "="*80 + "\n\n")
                    f.write(transcript)

            processed_count += 1
            logging.info(f"Successfully processed {video_id} ({metadata['title']})")

        except Exception as e:
            failed_count += 1
            logging.error(f"Failed to process {video_url}: {e}")

        progress_bar.set_postfix(processed=processed_count, skipped=skipped_count, failed=failed_count)

    print(f"\nCompleted: {processed_count} processed, {skipped_count} skipped, {failed_count} failed")

if __name__ == "__main__":
    main()
