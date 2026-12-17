import { describe, expect, it } from 'vitest'
import {
  attachmentAllowed,
  kindForFile,
} from '../src/renderer/src/components/chat/InputBox'

describe('Omnimodal input file recognition & modality gating', () => {
  it('recognizes image, video, audio, and text files by extension even when macOS MIME type is empty', () => {
    expect(kindForFile({ name: 'clip.wav', type: '' })).toBe('audio')
    expect(kindForFile({ name: 'track.flac', type: 'application/octet-stream' })).toBe('audio')
    expect(kindForFile({ name: 'voice.m4a', type: '' })).toBe('audio')
    expect(kindForFile({ name: 'scene.mov', type: '' })).toBe('video')
    expect(kindForFile({ name: 'sample.mkv', type: '' })).toBe('video')
    expect(kindForFile({ name: 'photo.webp', type: '' })).toBe('image')
    expect(kindForFile({ name: 'notes.md', type: '' })).toBe('text')
    expect(kindForFile({ name: 'archive.bin', type: 'application/octet-stream' })).toBeNull()
  })

  it('allows omnimodal aliases (vision, image_input, audio_input, video_input, omni)', () => {
    expect(attachmentAllowed('image', ['text', 'vision'])).toBe(true)
    expect(attachmentAllowed('image', ['text', 'image_input'])).toBe(true)
    expect(attachmentAllowed('audio', ['text', 'audio_input'])).toBe(true)
    expect(attachmentAllowed('audio', ['text', 'audio_in'])).toBe(true)
    expect(attachmentAllowed('video', ['text', 'video_input'])).toBe(true)
    expect(attachmentAllowed('audio', ['text', 'omni'])).toBe(true)
    expect(attachmentAllowed('video', ['text', 'omni'])).toBe(true)
    expect(attachmentAllowed('audio', ['text', 'vision'])).toBe(false)
    expect(attachmentAllowed('video', ['text', 'vision'])).toBe(false)
    expect(attachmentAllowed('text', ['text'])).toBe(true)
  })
})
