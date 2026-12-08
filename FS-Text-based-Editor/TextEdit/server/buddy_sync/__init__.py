"""Timeline sync, from Buddy (github.com/tofulover67/Buddy: app/pages/project_setup and
app/pages/podcast/sync), used here nearly as written. otio_engine reads and writes timelines as
OTIO; audio_sync matches recordings by their sound; podcast_sync lines up every camera and
recorder of one recording and lays them out a track each. ffmpeg_utils is this plugin's own:
the same calls, decoding with PyAV (already installed) instead of an ffmpeg program."""
