import { describe, expect, it } from 'vitest'
import { type VectorKeyframeTrack } from 'three'
import { AnimationLoader } from './AnimationLoader'
import { SkeletonType } from '../../enums/SkeletonType'

function create_animateur_file (): File {
  const asset = {
    format: 'fast-poser-asset',
    version: 1,
    type: 'animation',
    name: 'capture-test',
    keyframes: [
      {
        time: 0,
        pose: {
          Hips_0: {
            position: [0, 2.6, 0],
            quaternion: [0, 0, 0, 1]
          },
          Spine_0: {
            position: [0, 0.2, 0],
            quaternion: [0, 0, 0, 1]
          },
          Left_Upper_Arm_0: {
            position: [0.6, 1.1, 0],
            quaternion: [0, 0, 0, 1]
          },
          Hips_1: {
            position: [99, 99, 99],
            quaternion: [0, 0, 0, 1]
          }
        }
      },
      {
        time: 0.1,
        pose: {
          Hips_0: {
            position: [1, 2.8, -1],
            quaternion: [0, 0, 0, 1]
          },
          Spine_0: {
            position: [0, 0.2, 0],
            quaternion: [0, 0.2, 0, 0.98]
          },
          Left_Upper_Arm_0: {
            position: [0.6, 1.1, 0],
            quaternion: [0.1, 0, 0, 0.99]
          },
          Hips_1: {
            position: [99, 99, 99],
            quaternion: [0, 0, 0, 1]
          }
        }
      }
    ]
  }

  return new File([JSON.stringify(asset)], 'capture-test.animation.json', { type: 'application/json' })
}

describe('AnimationLoader animateur JSON import', () => {
  it('maps underscored Animateur joint names to Mesh2Motion human bones', async () => {
    const loader = new AnimationLoader()
    const clips = await loader.load_animations_from_file(create_animateur_file(), 1, {}, SkeletonType.Human)
    const track_names = clips[0].display_animation_clip.tracks.map(track => track.name)

    expect(track_names).toContain('pelvis.position')
    expect(track_names).toContain('pelvis.quaternion')
    expect(track_names).toContain('spine_03.quaternion')
    expect(track_names).toContain('upperarm_l.quaternion')
    expect(track_names).not.toContain('left.position')
  })

  it('imports only character zero from multi-character Animateur captures', async () => {
    const loader = new AnimationLoader()
    const clips = await loader.load_animations_from_file(create_animateur_file(), 1, {}, SkeletonType.Human)
    const pelvis_position_track = clips[0].display_animation_clip.tracks.find(track => track.name === 'pelvis.position') as VectorKeyframeTrack

    expect(Array.from(pelvis_position_track.times)).toEqual([0, 0.1])
    expect(pelvis_position_track.values[0]).toBeCloseTo(0)
    expect(pelvis_position_track.values[1]).toBeCloseTo(0.050100177526474)
    expect(pelvis_position_track.values[2]).toBeCloseTo(0.9167001247406006)
  })
})
