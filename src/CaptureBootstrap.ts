import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { load_current_capture_model } from './lib/CaptureModelHandoff.ts'

const ASSET_FORMAT = 'fast-poser-asset'
const ASSET_VERSION = 1
const MEDIAPIPE_TASKS_VISION_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21-rc.20250105/vision_bundle.mjs'
const MEDIAPIPE_WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21-rc.20250105/wasm'
const MEDIAPIPE_MODEL_PATH = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
const ROOT_BASE_POSITION = new THREE.Vector3(0, 2.6, 0)
const DOWN_AXIS = new THREE.Vector3(0, -1, 0)
const DEFAULT_COLOR = '#5eead4'
const DEFAULT_LANDMARK_VISIBILITY = 0.42
const UPPER_BODY_LANDMARK_VISIBILITY = 0.25
const MIN_POSE_DETECTION_CONFIDENCE = 0.4
const MIN_POSE_PRESENCE_CONFIDENCE = 0.4
const MIN_POSE_TRACKING_CONFIDENCE = 0.4
const MIN_CROP_SIZE = 0.08
const KEYFRAME_TIME_STEP = 0.1
const DEFAULT_HUMAN_MODEL_URL = 'models-variation/human-base.glb'

const BASE_JOINT_ORDER = [
  'Hips',
  'Spine',
  'Head',
  'Left_Upper_Arm',
  'Left_Lower_Arm',
  'Right_Upper_Arm',
  'Right_Lower_Arm',
  'Left_Upper_Leg',
  'Left_Lower_Leg',
  'Right_Upper_Leg',
  'Right_Lower_Leg'
] as const

const BASE_JOINT_PARENTS: Record<BaseJointName, BaseJointName | null> = {
  Hips: null,
  Spine: 'Hips',
  Head: 'Spine',
  Left_Upper_Arm: 'Spine',
  Left_Lower_Arm: 'Left_Upper_Arm',
  Right_Upper_Arm: 'Spine',
  Right_Lower_Arm: 'Right_Upper_Arm',
  Left_Upper_Leg: 'Hips',
  Left_Lower_Leg: 'Left_Upper_Leg',
  Right_Upper_Leg: 'Hips',
  Right_Lower_Leg: 'Right_Upper_Leg'
}

const STANDING_LOWER_BODY_JOINTS: BaseJointName[] = [
  'Hips',
  'Left_Upper_Leg',
  'Left_Lower_Leg',
  'Right_Upper_Leg',
  'Right_Lower_Leg'
]

const MESH2MOTION_CAPTURE_BONE_CANDIDATES: Record<BaseJointName, string[]> = {
  Hips: ['pelvis', 'hips'],
  Spine: ['spine_03', 'spine', 'chest'],
  Head: ['head'],
  Left_Upper_Arm: ['upperarm_l', 'leftupperarm', 'left_upper_arm'],
  Left_Lower_Arm: ['lowerarm_l', 'leftlowerarm', 'left_lower_arm'],
  Right_Upper_Arm: ['upperarm_r', 'rightupperarm', 'right_upper_arm'],
  Right_Lower_Arm: ['lowerarm_r', 'rightlowerarm', 'right_lower_arm'],
  Left_Upper_Leg: ['thigh_l', 'leftupleg', 'leftupperleg', 'left_upper_leg'],
  Left_Lower_Leg: ['calf_l', 'leftleg', 'leftlowerleg', 'left_lower_leg'],
  Right_Upper_Leg: ['thigh_r', 'rightupleg', 'rightupperleg', 'right_upper_leg'],
  Right_Lower_Leg: ['calf_r', 'rightleg', 'rightlowerleg', 'right_lower_leg']
}

const MODEL_DIRECTION_CHILD_CANDIDATES: Partial<Record<BaseJointName, string[]>> = {
  Hips: ['spine_03', 'spine_02', 'spine_01'],
  Spine: ['head', 'neck_01'],
  Left_Upper_Arm: ['lowerarm_l'],
  Left_Lower_Arm: ['hand_l'],
  Right_Upper_Arm: ['lowerarm_r'],
  Right_Lower_Arm: ['hand_r'],
  Left_Upper_Leg: ['calf_l'],
  Left_Lower_Leg: ['foot_l', 'ball_l'],
  Right_Upper_Leg: ['calf_r'],
  Right_Lower_Leg: ['foot_r', 'ball_r']
}

const MESH2MOTION_HUMAN_PELVIS_BIND_POSITION = new THREE.Vector3(0, 0.050100177526474, 0.9167001247406006)
const CAPTURE_ROOT_TO_MODEL_ROOT_SCALE = 0.35

const LM = {
  NOSE: 0,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28
}

const CONNECTIONS: Array<[number, number]> = [
  [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER],
  [LM.LEFT_SHOULDER, LM.LEFT_ELBOW],
  [LM.LEFT_ELBOW, LM.LEFT_WRIST],
  [LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW],
  [LM.RIGHT_ELBOW, LM.RIGHT_WRIST],
  [LM.LEFT_SHOULDER, LM.LEFT_HIP],
  [LM.RIGHT_SHOULDER, LM.RIGHT_HIP],
  [LM.LEFT_HIP, LM.RIGHT_HIP],
  [LM.LEFT_HIP, LM.LEFT_KNEE],
  [LM.LEFT_KNEE, LM.LEFT_ANKLE],
  [LM.RIGHT_HIP, LM.RIGHT_KNEE],
  [LM.RIGHT_KNEE, LM.RIGHT_ANKLE],
  [LM.NOSE, LM.LEFT_SHOULDER],
  [LM.NOSE, LM.RIGHT_SHOULDER]
]

type BaseJointName = typeof BASE_JOINT_ORDER[number]
type Tone = 'info' | 'success' | 'error'

interface CaptureUi {
  shareScreenBtn: HTMLButtonElement
  uploadVideoBtn: HTMLButtonElement
  videoFileInput: HTMLInputElement
  previewModelStatus: HTMLElement
  stopShareBtn: HTMLButtonElement
  neutralBtn: HTMLButtonElement
  recordBtn: HTMLButtonElement
  clearBtn: HTMLButtonElement
  exportBtn: HTMLButtonElement
  animationName: HTMLInputElement
  characterColor: HTMLInputElement
  sampleRate: HTMLSelectElement
  smoothing: HTMLInputElement
  smoothingValue: HTMLElement
  rootMotion: HTMLInputElement
  upperBodyOnly: HTMLInputElement
  focusCrop: HTMLInputElement
  resetCropBtn: HTMLButtonElement
  recordingBadge: HTMLElement
  trackedState: HTMLElement
  confidenceValue: HTMLElement
  frameCount: HTMLElement
  durationValue: HTMLElement
  statusText: HTMLElement
  videoMeta: HTMLElement
  sourceVideo: HTMLVideoElement
  poseOverlay: HTMLCanvasElement
  previewCanvas: HTMLCanvasElement
}

interface Landmark {
  x: number
  y: number
  z?: number
  visibility?: number
  presence?: number
}

type LandmarkList = Array<Landmark | null>

interface PosePacket {
  landmarks: LandmarkList
  worldLandmarks: LandmarkList
  sortX: number
  characterIndex: number
}

interface PoseTransform {
  position: THREE.Vector3
  quaternion: THREE.Quaternion
}

interface ModelBoneRestTransform {
  position: THREE.Vector3
  quaternion: THREE.Quaternion
  scale: THREE.Vector3
}

type PoseState = Record<string, PoseTransform>

interface SerializedTransform {
  position: [number, number, number]
  quaternion: [number, number, number, number]
}

interface RecordedFrame {
  time: number
  pose: Record<string, SerializedTransform>
}

interface RootBaseline {
  x: number
  y: number
  shoulderSpan: number
}

interface SourceRect {
  x: number
  y: number
  width: number
  height: number
}

interface CropDragState {
  start: SourcePoint
  current: SourcePoint
}

interface SourcePoint {
  x: number
  y: number
}

class CaptureApp {
  private readonly ui: CaptureUi
  private readonly gltfLoader = new GLTFLoader()
  private readonly scene = new THREE.Scene()
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100)
  private readonly renderer: THREE.WebGLRenderer
  private readonly orbitControls: OrbitControls
  private resizeObserver: ResizeObserver | null = null
  private previewRenderFrameId = 0

  private previewRoot: THREE.Group | null = null
  private defaultPoseState: PoseState = {}
  private currentPoseState: PoseState = {}
  private loadedModelFrame: THREE.Group | null = null
  private loadedModelRoot: THREE.Object3D | null = null
  private loadedModelHelper: THREE.Box3Helper | null = null
  private loadedSkeletonHelper: THREE.SkeletonHelper | null = null
  private loadedModelBones: Partial<Record<BaseJointName, THREE.Bone>> = {}
  private readonly loadedModelRestTransforms = new Map<THREE.Bone, ModelBoneRestTransform>()
  private loadedModelSourceUrl: string | null = null

  private mediaStream: MediaStream | null = null
  private uploadedVideoUrl: string | null = null
  private poseLandmarker: any = null
  private poseLandmarkerReady: Promise<any> | null = null

  private animationFrameId = 0
  private lastProcessedVideoTime = -1
  private isProcessingFrame = false
  private isRecording = false
  private recordingStartedAt = 0
  private lastSampledAt = -Infinity
  private recordedFrames: RecordedFrame[] = []
  private latestPosePackets: PosePacket[] = []
  private rootBaselines: Array<RootBaseline | undefined> = []

  private regionScanCanvas: HTMLCanvasElement | null = null
  private regionScanContext: CanvasRenderingContext2D | null = null
  private sourceCropRect: SourceRect | null = null
  private cropDragState: CropDragState | null = null

  constructor () {
    this.ui = this.cacheUi()
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.ui.previewCanvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true
    })
    this.orbitControls = new OrbitControls(this.camera, this.renderer.domElement)

    this.bindUi()
    this.initScene()
    this.createPreviewCharacter()
    this.defaultPoseState = this.captureCharacterPose()
    this.currentPoseState = this.clonePoseState(this.defaultPoseState)
    this.applyPoseState(this.currentPoseState)
    this.setGeneratedAnimationName()
    this.updateSmoothingLabel()
    this.updateRecordingUi()
    this.updateStats()
    this.handleResize()
    this.observeCanvasResizes()
    if (this.shouldSkipPoseTracker()) {
      this.setStatus('Pose tracker skipped for capture preview test.', 'info')
    } else {
      this.warmupMediaPipe()
    }
    void this.loadHandedOffPreviewModel()
    this.installDebugApi()
    window.addEventListener('resize', () => this.handleResize())
    window.requestAnimationFrame(() => this.handleResize())
  }

  private cacheUi (): CaptureUi {
    return {
      shareScreenBtn: this.getElement('share-screen-btn'),
      uploadVideoBtn: this.getElement('upload-video-btn'),
      videoFileInput: this.getElement('video-file-input'),
      previewModelStatus: this.getElement('preview-model-status'),
      stopShareBtn: this.getElement('stop-share-btn'),
      neutralBtn: this.getElement('neutral-btn'),
      recordBtn: this.getElement('record-btn'),
      clearBtn: this.getElement('clear-btn'),
      exportBtn: this.getElement('export-btn'),
      animationName: this.getElement('animation-name'),
      characterColor: this.getElement('character-color'),
      sampleRate: this.getElement('sample-rate'),
      smoothing: this.getElement('smoothing'),
      smoothingValue: this.getElement('smoothing-value'),
      rootMotion: this.getElement('root-motion'),
      upperBodyOnly: this.getElement('upper-body-only'),
      focusCrop: this.getElement('focus-crop'),
      resetCropBtn: this.getElement('reset-crop-btn'),
      recordingBadge: this.getElement('recording-badge'),
      trackedState: this.getElement('tracked-state'),
      confidenceValue: this.getElement('confidence-value'),
      frameCount: this.getElement('frame-count'),
      durationValue: this.getElement('duration-value'),
      statusText: this.getElement('status-text'),
      videoMeta: this.getElement('video-meta'),
      sourceVideo: this.getElement('source-video'),
      poseOverlay: this.getElement('pose-overlay'),
      previewCanvas: this.getElement('preview-canvas')
    }
  }

  private installDebugApi (): void {
    if (new URLSearchParams(window.location.search).get('captureDebugApi') !== '1') return

    const debugWindow = window as typeof window & {
      __mesh2motionCaptureApp?: {
        applySyntheticPose: () => Record<string, number | null>
      }
    }

    debugWindow.__mesh2motionCaptureApp = {
      applySyntheticPose: () => this.applySyntheticPoseForTest()
    }
  }

  private getElement<T extends HTMLElement> (id: string): T {
    const element = document.getElementById(id)
    if (element === null) {
      throw new Error(`Missing required capture UI element: ${id}`)
    }
    return element as T
  }

  private bindUi (): void {
    this.ui.shareScreenBtn.addEventListener('click', () => { void this.startScreenShare() })
    this.ui.uploadVideoBtn.addEventListener('click', () => this.ui.videoFileInput.click())
    this.ui.videoFileInput.addEventListener('change', event => { void this.handleVideoFileSelected(event) })
    this.ui.stopShareBtn.addEventListener('click', () => this.stopVideoSource({ preservePose: true }))
    this.ui.neutralBtn.addEventListener('click', () => this.captureNeutralPose())
    this.ui.recordBtn.addEventListener('click', () => this.toggleRecording())
    this.ui.clearBtn.addEventListener('click', () => this.clearRecording())
    this.ui.exportBtn.addEventListener('click', () => this.exportAnimation())
    this.ui.characterColor.addEventListener('input', () => this.setCharacterColor(this.ui.characterColor.value))
    this.ui.smoothing.addEventListener('input', () => this.updateSmoothingLabel())
    this.ui.upperBodyOnly.addEventListener('change', () => this.handleCaptureModeChanged())
    this.ui.focusCrop.addEventListener('change', () => this.handleFocusCropChanged())
    this.ui.resetCropBtn.addEventListener('click', () => this.resetSourceCrop())
    this.ui.poseOverlay.addEventListener('pointerdown', event => this.handleCropPointerDown(event))
    this.ui.poseOverlay.addEventListener('pointermove', event => this.handleCropPointerMove(event))
    this.ui.poseOverlay.addEventListener('pointerup', event => this.handleCropPointerUp(event))
    this.ui.poseOverlay.addEventListener('pointercancel', event => this.cancelCropDrag(event))
    this.ui.sourceVideo.addEventListener('loadedmetadata', () => {
      this.ui.videoMeta.textContent = `${this.ui.sourceVideo.videoWidth}x${this.ui.sourceVideo.videoHeight}`
      this.sourceCropRect = null
      this.resizeOverlayCanvas()
    })
    this.ui.sourceVideo.addEventListener('emptied', () => {
      this.ui.videoMeta.textContent = 'No source'
      this.clearOverlay()
    })
  }

  private initScene (): void {
    this.scene.background = new THREE.Color(0x111827)
    this.scene.fog = new THREE.Fog(0x111827, 10, 26)

    this.camera.position.set(0, 4.8, 10.5)
    this.renderer.setClearColor(0x111827, 1)
    this.renderer.setPixelRatio(window.devicePixelRatio)
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFShadowMap

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.65))

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35)
    keyLight.position.set(6, 10, 5)
    keyLight.castShadow = true
    keyLight.shadow.mapSize.width = 2048
    keyLight.shadow.mapSize.height = 2048
    this.scene.add(keyLight)

    const rimLight = new THREE.DirectionalLight(0x67e8f9, 0.65)
    rimLight.position.set(-6, 6, -4)
    this.scene.add(rimLight)

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(50, 50),
      new THREE.MeshStandardMaterial({ color: 0x1f3a4d, roughness: 0.9, metalness: 0.05 })
    )
    floor.rotation.x = -Math.PI / 2
    floor.receiveShadow = true
    this.scene.add(floor)
    this.scene.add(new THREE.GridHelper(30, 30, 0x8bd3ff, 0x2c5a73))

    this.orbitControls.enableDamping = true
    this.orbitControls.dampingFactor = 0.08
    this.orbitControls.target.set(0, 2.6, 0)
    this.orbitControls.maxPolarAngle = Math.PI / 2 - 0.08

    this.startRenderLoop()
  }

  private createPreviewCharacter (): void {
    if (this.previewRoot !== null) {
      this.scene.remove(this.previewRoot)
    }

    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color(this.ui.characterColor.value || DEFAULT_COLOR),
      roughness: 0.42,
      metalness: 0.08
    })

    const root = this.createLimb(1.0, 0.4, 0.6, 0, material, 'Hips')
    root.position.copy(ROOT_BASE_POSITION)

    const spine = this.createLimb(0.9, 1.2, 0.5, 0.6, material, 'Spine')
    spine.position.set(0, 0.2, 0)
    root.add(spine)

    const head = this.createLimb(0.7, 0.8, 0.7, 0.4, material, 'Head')
    head.position.set(0, 1.2, 0)
    spine.add(head)

    const armWidth = 0.25
    const leftUpperArm = this.createLimb(armWidth, 0.9, armWidth, -0.45, material, 'Left_Upper_Arm')
    leftUpperArm.position.set(0.6, 1.1, 0)
    spine.add(leftUpperArm)

    const leftLowerArm = this.createLimb(armWidth * 0.9, 0.9, armWidth * 0.9, -0.45, material, 'Left_Lower_Arm')
    leftLowerArm.position.set(0, -0.9, 0)
    leftUpperArm.add(leftLowerArm)

    const rightUpperArm = this.createLimb(armWidth, 0.9, armWidth, -0.45, material, 'Right_Upper_Arm')
    rightUpperArm.position.set(-0.6, 1.1, 0)
    spine.add(rightUpperArm)

    const rightLowerArm = this.createLimb(armWidth * 0.9, 0.9, armWidth * 0.9, -0.45, material, 'Right_Lower_Arm')
    rightLowerArm.position.set(0, -0.9, 0)
    rightUpperArm.add(rightLowerArm)

    const legWidth = 0.35
    const leftUpperLeg = this.createLimb(legWidth, 1.1, legWidth, -0.55, material, 'Left_Upper_Leg')
    leftUpperLeg.position.set(0.25, -0.2, 0)
    root.add(leftUpperLeg)

    const leftLowerLeg = this.createLimb(legWidth * 0.9, 1.1, legWidth * 0.9, -0.55, material, 'Left_Lower_Leg')
    leftLowerLeg.position.set(0, -1.1, 0)
    leftUpperLeg.add(leftLowerLeg)

    const rightUpperLeg = this.createLimb(legWidth, 1.1, legWidth, -0.55, material, 'Right_Upper_Leg')
    rightUpperLeg.position.set(-0.25, -0.2, 0)
    root.add(rightUpperLeg)

    const rightLowerLeg = this.createLimb(legWidth * 0.9, 1.1, legWidth * 0.9, -0.55, material, 'Right_Lower_Leg')
    rightLowerLeg.position.set(0, -1.1, 0)
    rightUpperLeg.add(rightLowerLeg)

    leftUpperArm.rotation.z = 0.2
    rightUpperArm.rotation.z = -0.2
    leftUpperLeg.rotation.x = 0.05
    rightUpperLeg.rotation.x = -0.05

    root.userData.characterColor = this.ui.characterColor.value || DEFAULT_COLOR
    this.previewRoot = root
    this.scene.add(root)
  }

  private async loadGltf (url: string): Promise<any> {
    return await new Promise((resolve, reject) => {
      this.gltfLoader.load(url, resolve, undefined, reject)
    })
  }

  private async loadHandedOffPreviewModel (): Promise<void> {
    if (this.shouldUseDefaultHumanPreview()) {
      await this.loadDefaultHumanPreviewModel()
      this.applyPoseState(this.currentPoseState)
      return
    }

    this.ui.previewModelStatus.textContent = 'Loading current Mesh2Motion rig...'

    try {
      const handoff = await load_current_capture_model()
      if (handoff === null) {
        await this.loadDefaultHumanPreviewModel()
        return
      }

      const modelBlob = new Blob([handoff.buffer], { type: 'model/gltf-binary' })
      const modelUrl = URL.createObjectURL(modelBlob)
      const gltf = await this.loadGltf(modelUrl)
      this.setPreviewModel(gltf.scene, handoff.name, modelUrl)
      this.applyPoseState(this.currentPoseState)
    } catch (error) {
      console.error(error)
      this.setStatus('Could not load the rig passed from Mesh2Motion. Loading the default Mesh2Motion human instead.', 'error')
      await this.loadDefaultHumanPreviewModel()
    }
  }

  private async loadDefaultHumanPreviewModel (): Promise<void> {
    this.ui.previewModelStatus.textContent = 'Loading default Mesh2Motion human...'
    try {
      const gltf = await this.loadGltf(DEFAULT_HUMAN_MODEL_URL)
      this.setPreviewModel(gltf.scene, 'Default Mesh2Motion Human', null)
      this.applyPoseState(this.currentPoseState)
    } catch (error) {
      console.error(error)
      this.ui.previewModelStatus.textContent = 'Could not load default Mesh2Motion human'
      this.setStatus('Could not load the default Mesh2Motion human model.', 'error')
    }
  }

  private setPreviewModel (modelRoot: THREE.Object3D, modelName: string, sourceUrl: string | null): void {
    this.clearPreviewModel({ skipStatus: true })

    this.loadedModelRoot = modelRoot
    this.loadedModelSourceUrl = sourceUrl
    this.loadedModelRoot.name = 'Capture Preview Model'
    const meshCount = this.prepareLoadedModelForPreview(this.loadedModelRoot)

    this.loadedModelFrame = new THREE.Group()
    this.loadedModelFrame.name = 'Capture Preview Model Frame'
    this.loadedModelFrame.add(this.loadedModelRoot)
    this.scene.add(this.loadedModelFrame)
    this.cacheLoadedModelBones()
    this.frameLoadedModel()

    this.setDriverCharacterVisible(meshCount === 0)

    this.createLoadedModelHelpers()

    const matchedBoneCount = Object.keys(this.loadedModelBones).length
    const meshLabel = `${meshCount} ${meshCount === 1 ? 'mesh' : 'meshes'}`
    this.ui.previewModelStatus.dataset.modelName = modelName
    this.ui.previewModelStatus.dataset.meshCount = String(meshCount)
    this.ui.previewModelStatus.dataset.mappedBoneCount = String(matchedBoneCount)
    this.ui.previewModelStatus.dataset.restPoseBoneCount = String(this.loadedModelRestTransforms.size)
    this.ui.previewModelStatus.dataset.driverVisible = String(meshCount === 0)
    this.ui.previewModelStatus.textContent = matchedBoneCount > 0
      ? `${modelName} (${matchedBoneCount} mapped bones, ${meshLabel}, original T-pose stored)`
      : `${modelName} (no matching rig bones, ${meshLabel})`

    if (meshCount === 0) {
      this.setStatus('Rig bones loaded, but no renderable mesh came through. The internal driver will still record captured motion.', 'error')
    } else if (matchedBoneCount === 0) {
      this.setStatus('Model loaded, but it does not expose Mesh2Motion human bones for live motion preview.', 'info')
    } else {
      this.setStatus('Preview model loaded in its original T-pose. Live capture will drive matching Mesh2Motion human bones.', 'success')
    }

    this.renderScene()
  }

  private clearPreviewModel (options: { skipStatus?: boolean } = {}): void {
    if (this.loadedModelRoot !== null) {
      this.clearLoadedModelHelpers()
      if (this.loadedModelFrame !== null) {
        this.scene.remove(this.loadedModelFrame)
      } else {
        this.scene.remove(this.loadedModelRoot)
      }
      this.disposeObject(this.loadedModelRoot)
      this.loadedModelRoot = null
    }

    this.loadedModelFrame = null

    if (this.loadedModelSourceUrl !== null) {
      URL.revokeObjectURL(this.loadedModelSourceUrl)
      this.loadedModelSourceUrl = null
    }

    this.loadedModelBones = {}
    this.loadedModelRestTransforms.clear()
    this.ui.previewModelStatus.textContent = 'No Mesh2Motion rig loaded'
    delete this.ui.previewModelStatus.dataset.modelName
    delete this.ui.previewModelStatus.dataset.meshCount
    delete this.ui.previewModelStatus.dataset.mappedBoneCount
    delete this.ui.previewModelStatus.dataset.restPoseBoneCount
    delete this.ui.previewModelStatus.dataset.driverVisible

    this.setDriverCharacterVisible(true)

    if (options.skipStatus !== true) {
      this.setStatus('Preview model cleared. Capture will use the internal driver only.', 'info')
    }
  }

  private setDriverCharacterVisible (visible: boolean): void {
    if (this.previewRoot === null) return
    this.previewRoot.visible = visible
    this.previewRoot.position.x = 0
  }

  private clearLoadedModelHelpers (): void {
    if (this.loadedModelHelper !== null) {
      this.scene.remove(this.loadedModelHelper)
      this.loadedModelHelper.dispose()
      this.loadedModelHelper = null
    }

    if (this.loadedSkeletonHelper !== null) {
      this.scene.remove(this.loadedSkeletonHelper)
      this.loadedSkeletonHelper.dispose()
      this.loadedSkeletonHelper = null
    }
  }

  private createLoadedModelHelpers (): void {
    if (this.loadedModelFrame === null) return

    this.clearLoadedModelHelpers()
    if (!this.shouldShowPreviewHelpers()) return

    const bounds = this.getRenderableBounds(this.loadedModelFrame)
    if (this.isUsableBounds(bounds)) {
      this.loadedModelHelper = new THREE.Box3Helper(bounds, 0xfacc15)
      this.scene.add(this.loadedModelHelper)
    }

    this.loadedSkeletonHelper = new THREE.SkeletonHelper(this.loadedModelFrame)
    this.loadedSkeletonHelper.visible = Object.keys(this.loadedModelBones).length > 0
    const helperMaterials = Array.isArray(this.loadedSkeletonHelper.material)
      ? this.loadedSkeletonHelper.material
      : [this.loadedSkeletonHelper.material]
    helperMaterials.forEach(material => {
      material.depthTest = false
    })
    this.loadedSkeletonHelper.renderOrder = 10
    this.scene.add(this.loadedSkeletonHelper)
  }

  private prepareLoadedModelForPreview (root: THREE.Object3D): number {
    let meshCount = 0

    root.traverse(object => {
      object.visible = true
      object.layers.set(0)

      if (!(object instanceof THREE.Mesh)) return

      meshCount += 1
      object.castShadow = true
      object.receiveShadow = true
      object.frustumCulled = false

      const materials = Array.isArray(object.material) ? object.material : [object.material]
      materials.forEach(material => {
        if (material === undefined) return
        material.side = THREE.DoubleSide
        material.transparent = false
        material.opacity = Math.max(material.opacity, 1)

        const previewMaterial = material as THREE.Material & { color?: THREE.Color, map?: THREE.Texture | null }
        if (previewMaterial.color instanceof THREE.Color && previewMaterial.map == null) {
          const colorLightness = previewMaterial.color.getHSL({ h: 0, s: 0, l: 0 }).l
          if (colorLightness < 0.08) {
            previewMaterial.color.set(DEFAULT_COLOR)
          }
        }

        material.needsUpdate = true
      })
    })

    return meshCount
  }

  private shouldUseDefaultHumanPreview (): boolean {
    const params = new URLSearchParams(window.location.search)
    return params.get('captureTestRig') === 'human' || params.get('testRig') === 'human'
  }

  private shouldSkipPoseTracker (): boolean {
    return new URLSearchParams(window.location.search).get('skipPoseTracker') === '1'
  }

  private shouldShowPreviewHelpers (): boolean {
    return new URLSearchParams(window.location.search).get('captureDebugHelpers') === '1'
  }

  private disposeObject (root: THREE.Object3D): void {
    root.traverse(object => {
      if (!(object instanceof THREE.Mesh)) return
      object.geometry?.dispose()
      const materials = Array.isArray(object.material) ? object.material : [object.material]
      materials.forEach(material => material?.dispose())
    })
  }

  private cacheLoadedModelBones (): void {
    this.loadedModelBones = {}
    this.loadedModelRestTransforms.clear()

    const bonesByName = new Map<string, THREE.Bone>()
    this.loadedModelRoot?.traverse(object => {
      if (!(object instanceof THREE.Bone)) return
      bonesByName.set(this.normalizeBoneName(object.name), object)
      this.loadedModelRestTransforms.set(object, {
        position: object.position.clone(),
        quaternion: object.quaternion.clone(),
        scale: object.scale.clone()
      })
    })

    BASE_JOINT_ORDER.forEach(baseName => {
      const candidates = MESH2MOTION_CAPTURE_BONE_CANDIDATES[baseName].map(name => this.normalizeBoneName(name))
      const bone = candidates.map(candidate => bonesByName.get(candidate)).find(Boolean)
      if (bone !== undefined) {
        this.loadedModelBones[baseName] = bone
      }
    })
  }

  private normalizeBoneName (name: string): string {
    return name.toLowerCase().replace(/[^a-z0-9]/g, '')
  }

  private frameLoadedModel (): void {
    if (this.loadedModelRoot === null || this.loadedModelFrame === null) return

    this.loadedModelFrame.position.set(0, 0, 0)
    this.loadedModelFrame.rotation.set(0, 0, 0)
    this.loadedModelFrame.scale.setScalar(1)
    this.loadedModelFrame.updateMatrixWorld(true)

    const box = this.getRenderableBounds(this.loadedModelFrame)
    if (!this.isUsableBounds(box)) {
      this.loadedModelFrame.position.copy(ROOT_BASE_POSITION)
      this.frameCameraToDefaultPreview()
      return
    }

    const size = box.getSize(new THREE.Vector3())
    const center = box.getCenter(new THREE.Vector3())
    const maxDimension = Math.max(size.x, size.y, size.z)
    const scale = THREE.MathUtils.clamp(3.8 / maxDimension, 0.00001, 1000)

    this.loadedModelFrame.scale.setScalar(scale)
    this.loadedModelFrame.position.set(
      -center.x * scale,
      -box.min.y * scale,
      -center.z * scale
    )
    this.loadedModelFrame.updateMatrixWorld(true)

    const framedBox = this.getRenderableBounds(this.loadedModelFrame)
    if (this.isUsableBounds(framedBox)) {
      this.frameCameraToBounds(framedBox)
    } else {
      this.frameCameraToDefaultPreview()
    }
  }

  private getRenderableBounds (root: THREE.Object3D): THREE.Box3 {
    const bounds = new THREE.Box3()
    root.updateMatrixWorld(true)

    root.traverse(object => {
      if (!(object instanceof THREE.Mesh) || object.geometry === undefined) return

      if (object.geometry.boundingBox === null) {
        object.geometry.computeBoundingBox()
      }

      const geometryBounds = object.geometry.boundingBox?.clone()
      if (geometryBounds === undefined) return

      geometryBounds.applyMatrix4(object.matrixWorld)
      bounds.union(geometryBounds)
    })

    return this.isUsableBounds(bounds) ? bounds : new THREE.Box3().setFromObject(root)
  }

  private isUsableBounds (box: THREE.Box3): boolean {
    if (box.isEmpty()) return false

    const size = box.getSize(new THREE.Vector3())
    const maxDimension = Math.max(size.x, size.y, size.z)
    return Number.isFinite(maxDimension) &&
      Number.isFinite(box.min.x) &&
      Number.isFinite(box.min.y) &&
      Number.isFinite(box.min.z) &&
      Number.isFinite(box.max.x) &&
      Number.isFinite(box.max.y) &&
      Number.isFinite(box.max.z) &&
      maxDimension > 1e-6
  }

  private frameCameraToBounds (box: THREE.Box3): void {
    const size = box.getSize(new THREE.Vector3())
    const center = box.getCenter(new THREE.Vector3())
    const verticalFov = THREE.MathUtils.degToRad(this.camera.fov)
    const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * this.camera.aspect)
    const verticalDistance = (size.y * 0.5) / Math.tan(verticalFov / 2)
    const horizontalDistance = (size.x * 0.5) / Math.tan(horizontalFov / 2)
    const depthDistance = size.z * 1.4
    const distance = THREE.MathUtils.clamp(
      Math.max(verticalDistance, horizontalDistance, depthDistance, 3) * 1.3,
      3,
      80
    )
    const viewDirection = new THREE.Vector3(0, 0.18, 1).normalize()
    const target = center.clone()

    this.orbitControls.target.copy(target)
    this.camera.position.copy(target).addScaledVector(viewDirection, distance)
    this.camera.near = Math.max(0.01, distance - Math.max(size.x, size.y, size.z) * 4)
    this.camera.far = Math.max(100, distance + Math.max(size.x, size.y, size.z) * 6)
    this.camera.lookAt(target)
    this.camera.updateProjectionMatrix()
    this.orbitControls.update()
  }

  private frameCameraToDefaultPreview (): void {
    this.camera.position.set(0, 4.8, 10.5)
    this.camera.near = 0.1
    this.camera.far = 100
    this.camera.updateProjectionMatrix()
    this.orbitControls.target.set(0, 2.6, 0)
    this.orbitControls.update()
  }

  private createLimb (
    width: number,
    height: number,
    depth: number,
    pivotYOffset: number,
    material: THREE.Material,
    name: BaseJointName
  ): THREE.Group {
    const group = new THREE.Group()
    group.name = this.getJointName(name)

    const geometry = new THREE.BoxGeometry(width, height, depth)
    geometry.translate(0, pivotYOffset, 0)

    const mesh = new THREE.Mesh(geometry, material)
    mesh.castShadow = true
    mesh.receiveShadow = true
    group.add(mesh)
    return group
  }

  private async warmupMediaPipe (): Promise<void> {
    try {
      await this.ensurePoseLandmarker()
      this.setStatus('Pose tracker ready. Share a screen or upload a video.', 'success')
    } catch (error) {
      console.error(error)
      this.setStatus('Pose tracker could not load. Check your connection and reload.', 'error')
    }
  }

  private async ensurePoseLandmarker (): Promise<any> {
    if (this.poseLandmarker !== null) {
      return this.poseLandmarker
    }
    if (this.poseLandmarkerReady !== null) {
      return await this.poseLandmarkerReady
    }

    this.setStatus('Loading MediaPipe pose tracker...', 'info')
    this.poseLandmarkerReady = (async () => {
      const visionModule = await import(/* @vite-ignore */ MEDIAPIPE_TASKS_VISION_URL)
      const vision = await (visionModule as any).FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT)

      try {
        this.poseLandmarker = await (visionModule as any).PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MEDIAPIPE_MODEL_PATH,
            delegate: 'GPU'
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: MIN_POSE_DETECTION_CONFIDENCE,
          minPosePresenceConfidence: MIN_POSE_PRESENCE_CONFIDENCE,
          minTrackingConfidence: MIN_POSE_TRACKING_CONFIDENCE
        })
      } catch (error) {
        console.warn('MediaPipe GPU delegate failed, falling back to CPU.', error)
        this.poseLandmarker = await (visionModule as any).PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: MEDIAPIPE_MODEL_PATH,
            delegate: 'CPU'
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: MIN_POSE_DETECTION_CONFIDENCE,
          minPosePresenceConfidence: MIN_POSE_PRESENCE_CONFIDENCE,
          minTrackingConfidence: MIN_POSE_TRACKING_CONFIDENCE
        })
      }

      return this.poseLandmarker
    })()

    return await this.poseLandmarkerReady
  }

  private async startScreenShare (): Promise<void> {
    try {
      await this.ensurePoseLandmarker()
      this.stopVideoSource({ preservePose: true, skipStatus: true })

      this.mediaStream = await navigator.mediaDevices.getDisplayMedia({
        video: {
          frameRate: { ideal: 30, max: 30 }
        },
        audio: false
      })

      const [videoTrack] = this.mediaStream.getVideoTracks()
      if (videoTrack !== undefined) {
        videoTrack.addEventListener('ended', () => {
          const activeTrack = this.mediaStream?.getVideoTracks()[0]
          if (activeTrack === videoTrack) {
            this.stopVideoSource({ preservePose: true })
          }
        })
        this.ui.videoMeta.textContent = videoTrack.label || 'Shared stream'
      }

      this.ui.sourceVideo.controls = false
      this.ui.sourceVideo.srcObject = this.mediaStream
      await this.ui.sourceVideo.play()
      this.rootBaselines = []
      this.lastProcessedVideoTime = -1
      this.resizeOverlayCanvas()
      this.processFrame()
      this.setStatus('Screen share connected. Play the reference video, then record once the skeleton locks.', 'success')
    } catch (error) {
      console.error(error)
      const message = (error as DOMException)?.name === 'NotAllowedError'
        ? 'Screen sharing was canceled or blocked.'
        : 'Could not start screen sharing.'
      this.setStatus(message, 'error')
    }
  }

  private stopVideoSource (options: { preservePose?: boolean, skipStatus?: boolean } = {}): void {
    if (this.animationFrameId !== 0) {
      window.cancelAnimationFrame(this.animationFrameId)
      this.animationFrameId = 0
    }

    if (this.mediaStream !== null) {
      this.mediaStream.getTracks().forEach(track => track.stop())
      this.mediaStream = null
    }

    if (this.uploadedVideoUrl !== null) {
      URL.revokeObjectURL(this.uploadedVideoUrl)
      this.uploadedVideoUrl = null
    }

    this.ui.sourceVideo.pause()
    this.ui.sourceVideo.srcObject = null
    this.ui.sourceVideo.removeAttribute('src')
    this.ui.sourceVideo.controls = false
    this.ui.sourceVideo.load()

    this.lastProcessedVideoTime = -1
    this.latestPosePackets = []
    this.ui.trackedState.textContent = 'Waiting'
    this.ui.confidenceValue.textContent = '0%'
    this.clearOverlay()

    if (options.preservePose !== true) {
      this.currentPoseState = this.clonePoseState(this.defaultPoseState)
      this.applyPoseState(this.currentPoseState)
    }

    if (options.skipStatus !== true) {
      this.setStatus('Video source stopped. Captured frames can still be exported.', 'info')
    }
  }

  private async handleVideoFileSelected (event: Event): Promise<void> {
    const file = (event.target as HTMLInputElement).files?.[0]
    if (file === undefined) return

    try {
      await this.ensurePoseLandmarker()
      this.stopVideoSource({ preservePose: true, skipStatus: true })

      this.uploadedVideoUrl = URL.createObjectURL(file)
      this.ui.sourceVideo.src = this.uploadedVideoUrl
      this.ui.sourceVideo.controls = true
      this.ui.videoMeta.textContent = file.name
      this.rootBaselines = []
      this.lastProcessedVideoTime = -1
      this.sourceCropRect = null

      await this.ui.sourceVideo.play()
      this.processFrame()
      this.setStatus('Video loaded. Play the clip and record once the skeleton locks.', 'success')
    } catch (error) {
      console.error(error)
      this.setStatus('Could not load that video file.', 'error')
    } finally {
      this.ui.videoFileInput.value = ''
    }
  }

  private processFrame = async (): Promise<void> => {
    this.animationFrameId = window.requestAnimationFrame(() => { void this.processFrame() })

    if (this.isProcessingFrame) return
    if (this.ui.sourceVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return
    if (this.ui.sourceVideo.currentTime === this.lastProcessedVideoTime && !this.isRecording) return

    this.lastProcessedVideoTime = this.ui.sourceVideo.currentTime
    this.isProcessingFrame = true

    try {
      const landmarker = await this.ensurePoseLandmarker()
      const detectionFrame = this.getDetectionFrame()
      const result = landmarker.detectForVideo(detectionFrame.source, performance.now())
      const posePackets = this.collectPosePackets(result, detectionFrame.region)

      if (posePackets.length === 0) {
        this.latestPosePackets = []
        this.ui.trackedState.textContent = 'Searching'
        this.ui.confidenceValue.textContent = '0%'
        this.clearOverlay()
        return
      }

      this.latestPosePackets = posePackets
      this.ui.trackedState.textContent = 'Locked'
      this.ui.confidenceValue.textContent = `${Math.round(this.getAveragePoseConfidence(posePackets) * 100)}%`
      this.drawOverlay(posePackets)

      const targetPose = this.clonePoseState(this.currentPoseState || this.defaultPoseState)
      const hasMappedPose = posePackets.some(packet => {
        return this.applyLandmarksToPose(targetPose, packet.landmarks, packet.worldLandmarks)
      })

      if (!hasMappedPose) return

      this.currentPoseState = this.smoothPoseState(
        this.currentPoseState,
        targetPose,
        Number.parseFloat(this.ui.smoothing.value) || 0
      )
      this.applyPoseState(this.currentPoseState)
      this.samplePoseIfRecording(performance.now())
    } catch (error) {
      console.error(error)
      this.setStatus('Pose detection hit an error while reading the video source.', 'error')
    } finally {
      this.isProcessingFrame = false
    }
  }

  private getDetectionFrame (): { source: HTMLVideoElement | HTMLCanvasElement, region: SourceRect | null } {
    const region = this.isFocusCropEnabled() ? this.sourceCropRect : null
    if (region === null) {
      return { source: this.ui.sourceVideo, region: null }
    }

    const sourceWidth = this.ui.sourceVideo.videoWidth || 0
    const sourceHeight = this.ui.sourceVideo.videoHeight || 0
    if (!sourceWidth || !sourceHeight || !this.drawRegionToScanCanvas(region, sourceWidth, sourceHeight)) {
      return { source: this.ui.sourceVideo, region: null }
    }

    return { source: this.regionScanCanvas as HTMLCanvasElement, region }
  }

  private drawRegionToScanCanvas (region: SourceRect, sourceWidth: number, sourceHeight: number): boolean {
    if (this.regionScanCanvas === null) {
      this.regionScanCanvas = document.createElement('canvas')
      this.regionScanContext = this.regionScanCanvas.getContext('2d', { willReadFrequently: true })
    }
    if (this.regionScanContext === null) return false

    const sourceX = Math.max(0, Math.floor(region.x * sourceWidth))
    const sourceY = Math.max(0, Math.floor(region.y * sourceHeight))
    const sourceRegionWidth = Math.min(sourceWidth - sourceX, Math.ceil(region.width * sourceWidth))
    const sourceRegionHeight = Math.min(sourceHeight - sourceY, Math.ceil(region.height * sourceHeight))
    if (sourceRegionWidth <= 0 || sourceRegionHeight <= 0) return false

    const targetWidth = Math.round(THREE.MathUtils.clamp(sourceRegionWidth, 320, 720))
    const targetHeight = Math.max(1, Math.round(sourceRegionHeight * (targetWidth / sourceRegionWidth)))

    if (this.regionScanCanvas.width !== targetWidth || this.regionScanCanvas.height !== targetHeight) {
      this.regionScanCanvas.width = targetWidth
      this.regionScanCanvas.height = targetHeight
    }

    this.regionScanContext.clearRect(0, 0, targetWidth, targetHeight)
    this.regionScanContext.drawImage(
      this.ui.sourceVideo,
      sourceX,
      sourceY,
      sourceRegionWidth,
      sourceRegionHeight,
      0,
      0,
      targetWidth,
      targetHeight
    )
    return true
  }

  private collectPosePackets (result: any, region: SourceRect | null): PosePacket[] {
    const landmarksList = Array.isArray(result?.landmarks) ? result.landmarks : []
    const worldLandmarksList = Array.isArray(result?.worldLandmarks) ? result.worldLandmarks : []

    return landmarksList
      .map((landmarks: LandmarkList, sourceIndex: number) => {
        const mappedLandmarks = region !== null ? this.mapRegionLandmarksToSource(landmarks, region) : landmarks
        return {
          landmarks: mappedLandmarks,
          worldLandmarks: worldLandmarksList[sourceIndex] as LandmarkList,
          sortX: this.getPoseSortX(mappedLandmarks),
          characterIndex: 0
        }
      })
      .filter((packet: PosePacket) => {
        return Array.isArray(packet.landmarks) &&
          Array.isArray(packet.worldLandmarks) &&
          Number.isFinite(packet.sortX) &&
          this.hasUsablePoseLandmarks(packet.landmarks)
      })
      .sort((a: PosePacket, b: PosePacket) => a.sortX - b.sortX)
      .slice(0, 1)
  }

  private mapRegionLandmarksToSource (landmarks: LandmarkList, region: SourceRect): LandmarkList {
    return (Array.isArray(landmarks) ? landmarks : []).map(landmark => {
      if (landmark === null) return null
      return {
        ...landmark,
        x: region.x + landmark.x * region.width,
        y: region.y + landmark.y * region.height
      }
    })
  }

  private applyLandmarksToPose (pose: PoseState, landmarks: LandmarkList, worldLandmarks: LandmarkList): boolean {
    const upperBodyOnly = this.isUpperBodyOnly()
    const hasShoulders = this.hasReliablePair(landmarks, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
    const hasHips = this.hasReliablePair(landmarks, LM.LEFT_HIP, LM.RIGHT_HIP)

    if (!this.hasUsablePoseLandmarks(landmarks) || (!upperBodyOnly && !hasHips)) {
      return false
    }

    if (upperBodyOnly) {
      this.resetStandingLowerBody(pose)
    }

    const worldQuaternionMap = this.getWorldQuaternionMap(pose)
    const world = worldLandmarks.map(landmark => this.toWorldVector(landmark))

    const hipsCenter = hasHips ? this.getReliableWorldCenter(world, landmarks, [LM.LEFT_HIP, LM.RIGHT_HIP]) : null
    const shouldersCenter = this.getReliableWorldCenter(world, landmarks, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER]) ??
      this.getReliableWorldCenter(world, landmarks, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW]) ??
      new THREE.Vector3(0, 1, 0)
    const torsoUp = hasHips && hipsCenter !== null
      ? this.directionBetween(hipsCenter, shouldersCenter)
      : this.estimateUpperBodyUp(world, shouldersCenter)
    const bodyLeft = this.averageDirection([
      hasHips ? this.directionBetween(world[LM.RIGHT_HIP], world[LM.LEFT_HIP]) : null,
      hasShoulders ? this.directionBetween(world[LM.RIGHT_SHOULDER], world[LM.LEFT_SHOULDER]) : null,
      new THREE.Vector3(1, 0, 0)
    ])

    if (torsoUp !== null && bodyLeft !== null) {
      const hipsWorldQuaternion = this.quaternionFromBasis(bodyLeft, torsoUp)
      if (!upperBodyOnly) {
        this.setWorldQuaternionOnPose(pose, worldQuaternionMap, 'Hips_0', hipsWorldQuaternion)
      }
      this.setWorldQuaternionOnPose(pose, worldQuaternionMap, 'Spine_0', hipsWorldQuaternion)
    }

    const headLeft = this.averageDirection([
      this.directionBetween(world[LM.RIGHT_EAR], world[LM.LEFT_EAR]),
      this.directionBetween(world[LM.RIGHT_SHOULDER], world[LM.LEFT_SHOULDER])
    ])
    const headUp = this.averageDirection([
      this.directionBetween(shouldersCenter, world[LM.NOSE]),
      torsoUp
    ])
    if (headLeft !== null && headUp !== null) {
      this.setWorldQuaternionOnPose(pose, worldQuaternionMap, 'Head_0', this.quaternionFromBasis(headLeft, headUp))
    }

    this.applyLimbDirection(pose, worldQuaternionMap, 'Left_Upper_Arm_0', this.landmarkDirection(world, landmarks, LM.LEFT_SHOULDER, LM.LEFT_ELBOW))
    this.applyLimbDirection(pose, worldQuaternionMap, 'Left_Lower_Arm_0', this.landmarkDirection(world, landmarks, LM.LEFT_ELBOW, LM.LEFT_WRIST))
    this.applyLimbDirection(pose, worldQuaternionMap, 'Right_Upper_Arm_0', this.landmarkDirection(world, landmarks, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW))
    this.applyLimbDirection(pose, worldQuaternionMap, 'Right_Lower_Arm_0', this.landmarkDirection(world, landmarks, LM.RIGHT_ELBOW, LM.RIGHT_WRIST))

    if (!upperBodyOnly) {
      this.applyLimbDirection(pose, worldQuaternionMap, 'Left_Upper_Leg_0', this.landmarkDirection(world, landmarks, LM.LEFT_HIP, LM.LEFT_KNEE))
      this.applyLimbDirection(pose, worldQuaternionMap, 'Left_Lower_Leg_0', this.landmarkDirection(world, landmarks, LM.LEFT_KNEE, LM.LEFT_ANKLE))
      this.applyLimbDirection(pose, worldQuaternionMap, 'Right_Upper_Leg_0', this.landmarkDirection(world, landmarks, LM.RIGHT_HIP, LM.RIGHT_KNEE))
      this.applyLimbDirection(pose, worldQuaternionMap, 'Right_Lower_Leg_0', this.landmarkDirection(world, landmarks, LM.RIGHT_KNEE, LM.RIGHT_ANKLE))
    }

    pose.Hips_0.position.copy(upperBodyOnly ? ROOT_BASE_POSITION : this.computeRootPosition(landmarks))
    return true
  }

  private resetStandingLowerBody (pose: PoseState): void {
    STANDING_LOWER_BODY_JOINTS.forEach(baseName => {
      const name = this.getJointName(baseName)
      const standingTransform = this.defaultPoseState[name]
      if (pose[name] === undefined || standingTransform === undefined) return
      pose[name].position.copy(standingTransform.position)
      pose[name].quaternion.copy(standingTransform.quaternion)
    })
    pose.Hips_0?.position.copy(ROOT_BASE_POSITION)
  }

  private applyLimbDirection (
    pose: PoseState,
    worldQuaternionMap: Record<string, THREE.Quaternion>,
    jointName: string,
    direction: THREE.Vector3 | null
  ): void {
    if (direction === null) return
    const worldQuaternion = new THREE.Quaternion().setFromUnitVectors(DOWN_AXIS, direction)
    this.setWorldQuaternionOnPose(pose, worldQuaternionMap, jointName, worldQuaternion)
  }

  private setWorldQuaternionOnPose (
    pose: PoseState,
    worldQuaternionMap: Record<string, THREE.Quaternion>,
    jointName: string,
    worldQuaternion: THREE.Quaternion
  ): void {
    const parsedJointName = this.parseJointName(jointName)
    if (parsedJointName === null) return

    const parentBaseName = BASE_JOINT_PARENTS[parsedJointName.baseName]
    const parentName = parentBaseName !== null ? this.getJointName(parentBaseName) : null

    if (pose[jointName] === undefined) return
    if (parentName !== null) {
      pose[jointName].quaternion.copy(worldQuaternionMap[parentName].clone().invert().multiply(worldQuaternion)).normalize()
    } else {
      pose[jointName].quaternion.copy(worldQuaternion).normalize()
    }

    worldQuaternionMap[jointName] = worldQuaternion.clone()
  }

  private getWorldQuaternionMap (pose: PoseState): Record<string, THREE.Quaternion> {
    const map: Record<string, THREE.Quaternion> = {}

    BASE_JOINT_ORDER.forEach(baseName => {
      const name = this.getJointName(baseName)
      const parentBaseName = BASE_JOINT_PARENTS[baseName]
      const parentName = parentBaseName !== null ? this.getJointName(parentBaseName) : null
      if (parentName === null) {
        map[name] = pose[name].quaternion.clone()
        return
      }

      map[name] = map[parentName].clone().multiply(pose[name].quaternion)
    })

    return map
  }

  private computeRootPosition (landmarks: LandmarkList): THREE.Vector3 {
    const rootPosition = ROOT_BASE_POSITION.clone()

    if (!this.ui.rootMotion.checked || this.isUpperBodyOnly()) {
      return rootPosition
    }

    const leftHip = landmarks[LM.LEFT_HIP]
    const rightHip = landmarks[LM.RIGHT_HIP]
    const leftShoulder = landmarks[LM.LEFT_SHOULDER]
    const rightShoulder = landmarks[LM.RIGHT_SHOULDER]

    if (leftHip === null || rightHip === null || leftShoulder === null || rightShoulder === null) {
      return rootPosition
    }

    const hipCenter = this.midpointLandmark(leftHip, rightHip)
    const shoulderSpan = this.distance2D(leftShoulder, rightShoulder)

    if (this.rootBaselines[0] === undefined) {
      this.rootBaselines[0] = {
        x: hipCenter.x,
        y: hipCenter.y,
        shoulderSpan: shoulderSpan || 0.2
      }
    }

    const rootBaseline = this.rootBaselines[0]
    const deltaX = (hipCenter.x - rootBaseline.x) * 8
    const deltaY = (rootBaseline.y - hipCenter.y) * 10
    const depthDelta = (shoulderSpan - rootBaseline.shoulderSpan) * 9

    rootPosition.x = THREE.MathUtils.clamp(rootPosition.x + deltaX, -4.5, 4.5)
    rootPosition.y = THREE.MathUtils.clamp(ROOT_BASE_POSITION.y + deltaY, 1.1, 6.4)
    rootPosition.z = THREE.MathUtils.clamp(ROOT_BASE_POSITION.z + depthDelta, -3.25, 3.25)

    return rootPosition
  }

  private smoothPoseState (previousPose: PoseState, nextPose: PoseState, smoothing: number): PoseState {
    if (previousPose === undefined) {
      return this.clonePoseState(nextPose)
    }

    const alpha = THREE.MathUtils.clamp(1 - smoothing, 0.05, 1)
    const pose = this.clonePoseState(previousPose)

    Object.entries(nextPose).forEach(([name, transform]) => {
      if (pose[name] === undefined) {
        pose[name] = {
          position: transform.position.clone(),
          quaternion: transform.quaternion.clone()
        }
        return
      }

      pose[name].position.lerp(transform.position, alpha)
      pose[name].quaternion.slerp(transform.quaternion, alpha).normalize()
    })

    return pose
  }

  private captureCharacterPose (): PoseState {
    const pose: PoseState = {}
    this.previewRoot?.traverse(object => {
      if (!(object instanceof THREE.Group) || !this.isKnownJointName(object.name)) return
      pose[object.name] = {
        position: object.position.clone(),
        quaternion: object.quaternion.clone()
      }
    })
    return pose
  }

  private clonePoseState (source: PoseState): PoseState {
    const pose: PoseState = {}
    Object.entries(source).forEach(([name, transform]) => {
      pose[name] = {
        position: transform.position.clone(),
        quaternion: transform.quaternion.clone()
      }
    })
    return pose
  }

  private applyPoseState (pose: PoseState): void {
    this.previewRoot?.traverse(object => {
      if (!(object instanceof THREE.Group) || pose[object.name] === undefined) return
      object.position.copy(pose[object.name].position)
      object.quaternion.copy(pose[object.name].quaternion)
    })
    this.applyPoseStateToPreviewModel(pose)
  }

  private applyPoseStateToPreviewModel (pose: PoseState): void {
    if (this.loadedModelRoot === null) return

    this.loadedModelRestTransforms.forEach((restTransform, bone) => {
      bone.position.copy(restTransform.position)
      bone.quaternion.copy(restTransform.quaternion)
      bone.scale.copy(restTransform.scale)
    })

    if (this.latestPosePackets.length === 0) {
      this.loadedModelRoot.updateMatrixWorld(true)
      return
    }

    const poseWorldQuaternionMap = this.getWorldQuaternionMap(pose)

    BASE_JOINT_ORDER.forEach(baseName => {
      const bone = this.loadedModelBones[baseName]
      const transform = pose[this.getJointName(baseName)]
      const restTransform = bone !== undefined ? this.loadedModelRestTransforms.get(bone) : undefined
      if (bone === undefined || transform === undefined || restTransform === undefined) return

      if (baseName === 'Hips') {
        const sourceBasePosition = this.defaultPoseState.Hips_0?.position ?? ROOT_BASE_POSITION
        const rootDelta = transform.position.clone().sub(sourceBasePosition).multiplyScalar(CAPTURE_ROOT_TO_MODEL_ROOT_SCALE)
        bone.position.copy(restTransform.position ?? MESH2MOTION_HUMAN_PELVIS_BIND_POSITION).add(rootDelta)
      }

      const targetDirection = this.getTargetDirectionFromPose(baseName, poseWorldQuaternionMap)
      this.alignModelBoneToWorldDirection(baseName, bone, targetDirection)
    })

    this.loadedModelRoot.updateMatrixWorld(true)
  }

  private getTargetDirectionFromPose (
    baseName: BaseJointName,
    poseWorldQuaternionMap: Record<string, THREE.Quaternion>
  ): THREE.Vector3 | null {
    const worldQuaternion = poseWorldQuaternionMap[this.getJointName(baseName)]
    if (worldQuaternion === undefined) return null

    const sourceAxis = baseName === 'Hips' || baseName === 'Spine' || baseName === 'Head'
      ? new THREE.Vector3(0, 1, 0)
      : DOWN_AXIS.clone()

    return sourceAxis.applyQuaternion(worldQuaternion).normalize()
  }

  private alignModelBoneToWorldDirection (
    baseName: BaseJointName,
    bone: THREE.Bone,
    targetDirection: THREE.Vector3 | null
  ): void {
    if (targetDirection === null || targetDirection.lengthSq() < 1e-8) return

    this.loadedModelRoot?.updateMatrixWorld(true)
    const currentDirection = this.getModelBoneDirection(baseName, bone)
    if (currentDirection === null) return

    const deltaWorld = new THREE.Quaternion().setFromUnitVectors(currentDirection, targetDirection.clone().normalize())
    const currentWorldQuaternion = bone.getWorldQuaternion(new THREE.Quaternion())
    const desiredWorldQuaternion = deltaWorld.multiply(currentWorldQuaternion).normalize()

    const parentWorldQuaternion = bone.parent?.getWorldQuaternion(new THREE.Quaternion()) ?? new THREE.Quaternion()
    bone.quaternion.copy(parentWorldQuaternion.invert().multiply(desiredWorldQuaternion)).normalize()
    bone.updateMatrixWorld(true)
  }

  private getModelBoneDirection (baseName: BaseJointName, bone: THREE.Bone): THREE.Vector3 | null {
    const child = this.findDirectionChildBone(baseName, bone)
    if (child === null) return null

    const start = bone.getWorldPosition(new THREE.Vector3())
    const end = child.getWorldPosition(new THREE.Vector3())
    return this.directionBetween(start, end)
  }

  private findDirectionChildBone (baseName: BaseJointName, bone: THREE.Bone): THREE.Bone | null {
    const candidates = MODEL_DIRECTION_CHILD_CANDIDATES[baseName]?.map(name => this.normalizeBoneName(name)) ?? []
    let firstDescendant: THREE.Bone | null = null
    let matchedDescendant: THREE.Bone | null = null

    bone.traverse(object => {
      if (object === bone || !(object instanceof THREE.Bone)) return
      firstDescendant ??= object
      if (matchedDescendant === null && candidates.includes(this.normalizeBoneName(object.name))) {
        matchedDescendant = object
      }
    })

    return matchedDescendant ?? firstDescendant
  }

  private applySyntheticPoseForTest (): Record<string, number | null> {
    const pose = this.clonePoseState(this.defaultPoseState)
    const worldQuaternionMap = this.getWorldQuaternionMap(pose)
    const targets: Partial<Record<BaseJointName, THREE.Vector3>> = {
      Left_Upper_Arm: new THREE.Vector3(0.15, 0.96, -0.22).normalize(),
      Left_Lower_Arm: new THREE.Vector3(0.05, 0.98, -0.18).normalize(),
      Right_Upper_Arm: new THREE.Vector3(-0.92, 0.18, -0.34).normalize(),
      Right_Lower_Arm: new THREE.Vector3(-0.88, 0.1, -0.46).normalize(),
      Left_Upper_Leg: new THREE.Vector3(0.28, -0.92, 0.26).normalize(),
      Left_Lower_Leg: new THREE.Vector3(0.18, -0.98, 0.08).normalize(),
      Right_Upper_Leg: new THREE.Vector3(-0.52, -0.72, -0.45).normalize(),
      Right_Lower_Leg: new THREE.Vector3(-0.25, -0.92, -0.3).normalize()
    }

    Object.entries(targets).forEach(([baseName, direction]) => {
      this.applyLimbDirection(pose, worldQuaternionMap, this.getJointName(baseName as BaseJointName), direction)
    })

    this.latestPosePackets = [{} as PosePacket]
    this.currentPoseState = pose
    this.applyPoseState(pose)

    const diagnostics: Record<string, number | null> = {}
    Object.entries(targets).forEach(([baseName, targetDirection]) => {
      const bone = this.loadedModelBones[baseName as BaseJointName]
      const modelDirection = bone !== undefined ? this.getModelBoneDirection(baseName as BaseJointName, bone) : null
      diagnostics[baseName] = modelDirection !== null ? modelDirection.dot(targetDirection) : null
    })

    return diagnostics
  }

  private samplePoseIfRecording (nowMs: number): void {
    if (!this.isRecording) return

    const interval = 1 / (Number.parseInt(this.ui.sampleRate.value, 10) || 10)
    const elapsedSeconds = (nowMs - this.recordingStartedAt) / 1000

    if (elapsedSeconds + 1e-6 < this.lastSampledAt + interval) {
      return
    }

    const roundedTime = this.roundTime(elapsedSeconds)
    const serializedPose = this.serializePose(this.currentPoseState)
    const lastFrame = this.recordedFrames[this.recordedFrames.length - 1]

    if (lastFrame !== undefined && Math.abs(lastFrame.time - roundedTime) < 1e-6) {
      lastFrame.pose = serializedPose
    } else {
      this.recordedFrames.push({
        time: roundedTime,
        pose: serializedPose
      })
    }

    this.lastSampledAt = roundedTime
    this.updateStats()
  }

  private toggleRecording (): void {
    if (this.isRecording) {
      this.stopRecording()
      return
    }

    if (this.latestPosePackets.length === 0) {
      this.setStatus('Wait for a tracked performer before recording.', 'error')
      return
    }

    if (!this.ui.animationName.value.trim()) {
      this.setGeneratedAnimationName()
    }

    this.recordedFrames = []
    this.isRecording = true
    this.recordingStartedAt = performance.now()
    this.lastSampledAt = -Infinity
    if (this.ui.rootMotion.checked) {
      this.captureNeutralPose({ quiet: true })
    }
    this.samplePoseIfRecording(this.recordingStartedAt)
    this.updateRecordingUi()
    this.setStatus('Recording started. Stop recording when the source move is done.', 'success')
  }

  private stopRecording (): void {
    this.isRecording = false
    this.updateRecordingUi()
    this.updateStats()
    this.setStatus(
      this.recordedFrames.length > 0
        ? `Recording stopped with ${this.recordedFrames.length} captured keyframes.`
        : 'Recording stopped before any keyframes were captured.',
      this.recordedFrames.length > 0 ? 'success' : 'info'
    )
  }

  private clearRecording (): void {
    this.isRecording = false
    this.recordedFrames = []
    this.lastSampledAt = -Infinity
    this.rootBaselines = []
    this.currentPoseState = this.clonePoseState(this.defaultPoseState)
    this.applyPoseState(this.currentPoseState)
    this.updateRecordingUi()
    this.updateStats()
    this.setStatus('Capture cleared. Record a new take from the current source or load another one.', 'info')
  }

  private captureNeutralPose (options: { quiet?: boolean } = {}): void {
    if (this.isUpperBodyOnly()) {
      this.rootBaselines = []
      if (options.quiet !== true) {
        this.setStatus('Upper-body mode keeps hips and legs planted, so neutral root motion is skipped.', 'info')
      }
      return
    }

    if (this.latestPosePackets.length === 0) {
      if (options.quiet !== true) {
        this.setStatus('A tracked performer is required before setting neutral.', 'error')
      }
      return
    }

    const packet = this.latestPosePackets[0]
    const hipCenter = this.midpointLandmark(packet.landmarks[LM.LEFT_HIP], packet.landmarks[LM.RIGHT_HIP])
    const shoulderSpan = this.distance2D(packet.landmarks[LM.LEFT_SHOULDER], packet.landmarks[LM.RIGHT_SHOULDER])

    this.rootBaselines[0] = {
      x: hipCenter.x,
      y: hipCenter.y,
      shoulderSpan: shoulderSpan || 0.2
    }

    if (options.quiet !== true) {
      this.setStatus('Neutral pose captured. Root motion will be measured relative to this frame.', 'success')
    }
  }

  private createAnimationAsset (): unknown {
    if (this.recordedFrames.length === 0) {
      throw new Error('Record at least one keyframe before exporting.')
    }

    const name = this.ensureAnimationName()
    const uniqueFrames = new Map<string, RecordedFrame>()
    this.recordedFrames.forEach(frame => {
      uniqueFrames.set(frame.time.toFixed(1), {
        time: this.roundTime(frame.time),
        pose: frame.pose
      })
    })

    return {
      format: ASSET_FORMAT,
      version: ASSET_VERSION,
      type: 'animation',
      name,
      savedAt: new Date().toISOString(),
      scene: {
        characterCount: 1,
        characterColors: [this.ui.characterColor.value || DEFAULT_COLOR]
      },
      playbackSpeed: 1,
      keyframes: Array.from(uniqueFrames.values()).sort((a, b) => a.time - b.time)
    }
  }

  private exportAnimation (): void {
    try {
      const asset = this.createAnimationAsset()
      const blob = new Blob([JSON.stringify(asset, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      const safeName = this.ensureAnimationName().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '') || 'motion-capture'

      link.href = url
      link.download = `${safeName}.animation.json`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)

      this.setStatus(`Animation "${this.ensureAnimationName()}" exported. Import the JSON from the animation list.`, 'success')
    } catch (error) {
      this.setStatus(error instanceof Error ? error.message : 'Could not export the animation.', 'error')
    }
  }

  private serializePose (pose: PoseState): Record<string, SerializedTransform> {
    const serialized: Record<string, SerializedTransform> = {}

    BASE_JOINT_ORDER.forEach(baseName => {
      const name = this.getJointName(baseName)
      const transform = pose[name]
      if (transform === undefined) return
      serialized[name] = {
        position: [transform.position.x, transform.position.y, transform.position.z],
        quaternion: [
          transform.quaternion.x,
          transform.quaternion.y,
          transform.quaternion.z,
          transform.quaternion.w
        ]
      }
    })

    return serialized
  }

  private handleCaptureModeChanged (): void {
    if (this.isRecording) {
      this.stopRecording()
    }

    this.recordedFrames = []
    this.lastSampledAt = -Infinity
    this.rootBaselines = []
    this.currentPoseState = this.clonePoseState(this.defaultPoseState)
    this.applyPoseState(this.currentPoseState)
    this.updateStats()
    this.updateCaptureModeUi()
    this.setStatus(
      this.isUpperBodyOnly()
        ? 'Upper-body capture is ready. Hips and legs will stay planted.'
        : 'Full-body capture is ready.',
      'success'
    )
  }

  private updateCaptureModeUi (): void {
    const upperBodyOnly = this.isUpperBodyOnly()
    this.ui.rootMotion.disabled = upperBodyOnly
    this.ui.rootMotion.closest('label')?.classList.toggle('is-disabled', upperBodyOnly)
    if (upperBodyOnly) {
      this.ui.rootMotion.checked = false
    }
    this.ui.poseOverlay.classList.toggle('crop-active', this.isFocusCropEnabled())
    this.ui.resetCropBtn.disabled = !this.isFocusCropEnabled()
  }

  private updateRecordingUi (): void {
    this.ui.recordBtn.textContent = this.isRecording ? 'Stop Record' : 'Start Record'
    this.ui.recordBtn.classList.toggle('recording', this.isRecording)
    this.ui.recordingBadge.textContent = this.isRecording ? 'Recording' : 'Idle'
    this.ui.recordingBadge.classList.toggle('recording', this.isRecording)
  }

  private updateStats (): void {
    this.ui.frameCount.textContent = String(this.recordedFrames.length)
    const lastTime = this.recordedFrames.length > 0 ? this.recordedFrames[this.recordedFrames.length - 1].time : 0
    this.ui.durationValue.textContent = `${lastTime.toFixed(1)}s`
  }

  private updateSmoothingLabel (): void {
    this.ui.smoothingValue.textContent = (Number.parseFloat(this.ui.smoothing.value) || 0).toFixed(2)
  }

  private setGeneratedAnimationName (): void {
    if (this.ui.animationName.value.trim()) return

    const now = new Date()
    const datePart = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(now.getDate()).padStart(2, '0')}`
    const timePart = `${String(now.getHours()).padStart(2, '0')}${String(now.getMinutes()).padStart(2, '0')}`
    this.ui.animationName.value = `capture-${datePart}-${timePart}`
  }

  private ensureAnimationName (): string {
    const trimmed = this.ui.animationName.value.trim()
    if (trimmed) return trimmed
    this.setGeneratedAnimationName()
    return this.ui.animationName.value.trim()
  }

  private handleFocusCropChanged (): void {
    this.cropDragState = null
    this.updateCaptureModeUi()
    this.clearOverlay()

    if (this.isFocusCropEnabled()) {
      this.setStatus('Focus crop enabled. Drag around the source video inside the feed.', 'info')
    } else {
      this.sourceCropRect = null
      this.setStatus('Focus crop disabled. Tracking will use the full source.', 'info')
    }
  }

  private resetSourceCrop (): void {
    this.sourceCropRect = null
    this.cropDragState = null
    this.clearOverlay()
    this.setStatus('Crop reset. Drag over the feed to set a tighter tracking area.', 'info')
  }

  private handleCropPointerDown (event: PointerEvent): void {
    if (!this.isFocusCropEnabled()) return
    const point = this.getSourcePointFromOverlayEvent(event)
    if (point === null) return

    event.preventDefault()
    this.ui.poseOverlay.setPointerCapture(event.pointerId)
    this.cropDragState = { start: point, current: point }
    this.drawOverlay(this.latestPosePackets)
  }

  private handleCropPointerMove (event: PointerEvent): void {
    if (this.cropDragState === null || !this.isFocusCropEnabled()) return
    const point = this.getSourcePointFromOverlayEvent(event)
    if (point === null) return

    event.preventDefault()
    this.cropDragState.current = point
    this.drawOverlay(this.latestPosePackets)
  }

  private handleCropPointerUp (event: PointerEvent): void {
    if (this.cropDragState === null || !this.isFocusCropEnabled()) return
    const point = this.getSourcePointFromOverlayEvent(event)
    event.preventDefault()
    this.ui.poseOverlay.releasePointerCapture(event.pointerId)

    if (point !== null) {
      this.cropDragState.current = point
    }

    const cropRect = this.normalizeCropRect(this.cropDragState.start, this.cropDragState.current)
    this.cropDragState = null

    if (cropRect !== null && cropRect.width >= MIN_CROP_SIZE && cropRect.height >= MIN_CROP_SIZE) {
      this.sourceCropRect = cropRect
      this.lastProcessedVideoTime = -1
      this.setStatus('Focus crop set. Tracking now ignores the area outside that rectangle.', 'success')
    } else {
      this.setStatus('Crop was too small. Drag a larger rectangle around the source video.', 'error')
    }

    this.drawOverlay(this.latestPosePackets)
  }

  private cancelCropDrag (event: PointerEvent): void {
    if (this.cropDragState === null) return
    this.ui.poseOverlay.releasePointerCapture(event.pointerId)
    this.cropDragState = null
    this.drawOverlay(this.latestPosePackets)
  }

  private getSourcePointFromOverlayEvent (event: PointerEvent): SourcePoint | null {
    const bounds = this.ui.poseOverlay.getBoundingClientRect()
    const x = event.clientX - bounds.left
    const y = event.clientY - bounds.top
    const displayRect = this.getContainedVideoRect(
      this.ui.poseOverlay.clientWidth || 1,
      this.ui.poseOverlay.clientHeight || 1,
      this.ui.sourceVideo.videoWidth || 1,
      this.ui.sourceVideo.videoHeight || 1
    )

    if (displayRect.width <= 0 || displayRect.height <= 0) return null

    return {
      x: THREE.MathUtils.clamp((x - displayRect.x) / displayRect.width, 0, 1),
      y: THREE.MathUtils.clamp((y - displayRect.y) / displayRect.height, 0, 1)
    }
  }

  private normalizeCropRect (start: SourcePoint, end: SourcePoint): SourceRect | null {
    const x = Math.min(start.x, end.x)
    const y = Math.min(start.y, end.y)
    const width = Math.abs(start.x - end.x)
    const height = Math.abs(start.y - end.y)
    return { x, y, width, height }
  }

  private drawOverlay (posePackets: PosePacket[]): void {
    this.resizeOverlayCanvas()

    const context = this.ui.poseOverlay.getContext('2d')
    if (context === null) return

    const width = this.ui.poseOverlay.width
    const height = this.ui.poseOverlay.height
    context.clearRect(0, 0, width, height)

    const rect = this.getContainedVideoRect(width, height, this.ui.sourceVideo.videoWidth || 1, this.ui.sourceVideo.videoHeight || 1)
    this.drawSourceCropOverlay(context, rect)

    context.lineWidth = 3
    context.lineCap = 'round'
    context.strokeStyle = this.ui.characterColor.value || DEFAULT_COLOR
    context.fillStyle = this.ui.characterColor.value || DEFAULT_COLOR
    context.shadowBlur = 12
    context.shadowColor = 'rgba(94, 234, 212, 0.45)'

    posePackets.forEach(packet => {
      CONNECTIONS.forEach(([startIndex, endIndex]) => {
        const start = packet.landmarks[startIndex]
        const end = packet.landmarks[endIndex]
        if (!this.isReliableLandmark(start) || !this.isReliableLandmark(end)) return

        const startPoint = this.projectLandmark(start, rect)
        const endPoint = this.projectLandmark(end, rect)

        context.beginPath()
        context.moveTo(startPoint.x, startPoint.y)
        context.lineTo(endPoint.x, endPoint.y)
        context.stroke()
      })

      context.shadowBlur = 0
      packet.landmarks.forEach(landmark => {
        if (!this.isReliableLandmark(landmark)) return
        const point = this.projectLandmark(landmark, rect)
        context.beginPath()
        context.arc(point.x, point.y, 4, 0, Math.PI * 2)
        context.fill()
      })
      context.shadowBlur = 12
    })
  }

  private clearOverlay (): void {
    this.resizeOverlayCanvas()
    const context = this.ui.poseOverlay.getContext('2d')
    if (context === null) return

    context.clearRect(0, 0, this.ui.poseOverlay.width, this.ui.poseOverlay.height)
    const rect = this.getContainedVideoRect(
      this.ui.poseOverlay.width || 1,
      this.ui.poseOverlay.height || 1,
      this.ui.sourceVideo.videoWidth || 1,
      this.ui.sourceVideo.videoHeight || 1
    )
    this.drawSourceCropOverlay(context, rect)
  }

  private drawSourceCropOverlay (context: CanvasRenderingContext2D, displayRect: SourceRect): void {
    const cropRect = this.cropDragState !== null
      ? this.normalizeCropRect(this.cropDragState.start, this.cropDragState.current)
      : this.isFocusCropEnabled() ? this.sourceCropRect : null
    if (cropRect === null) return

    const x = displayRect.x + cropRect.x * displayRect.width
    const y = displayRect.y + cropRect.y * displayRect.height
    const width = cropRect.width * displayRect.width
    const height = cropRect.height * displayRect.height

    context.save()
    context.lineWidth = 2
    context.setLineDash([8, 6])
    context.strokeStyle = 'rgba(34, 211, 238, 0.95)'
    context.fillStyle = 'rgba(34, 211, 238, 0.08)'
    context.fillRect(x, y, width, height)
    context.strokeRect(x, y, width, height)
    context.restore()
  }

  private projectLandmark (landmark: Landmark, rect: SourceRect): SourcePoint {
    return {
      x: rect.x + landmark.x * rect.width,
      y: rect.y + landmark.y * rect.height
    }
  }

  private getContainedVideoRect (canvasWidth: number, canvasHeight: number, videoWidth: number, videoHeight: number): SourceRect {
    const canvasAspect = canvasWidth / canvasHeight
    const videoAspect = videoWidth / videoHeight

    if (!Number.isFinite(videoAspect) || videoAspect <= 0) {
      return { x: 0, y: 0, width: canvasWidth, height: canvasHeight }
    }

    if (videoAspect > canvasAspect) {
      const width = canvasWidth
      const height = width / videoAspect
      return { x: 0, y: (canvasHeight - height) / 2, width, height }
    }

    const height = canvasHeight
    const width = height * videoAspect
    return { x: (canvasWidth - width) / 2, y: 0, width, height }
  }

  private handleResize (): void {
    const width = this.ui.previewCanvas.clientWidth || 1
    const height = this.ui.previewCanvas.clientHeight || 1
    this.camera.aspect = width / height
    this.camera.updateProjectionMatrix()
    this.renderer.setSize(width, height, false)
    this.resizeOverlayCanvas()

    if (this.loadedModelFrame !== null) {
      this.frameLoadedModel()
    }

    this.renderPreviewFrame()
  }

  private observeCanvasResizes (): void {
    if (!('ResizeObserver' in window)) return

    this.resizeObserver = new ResizeObserver(() => this.handleResize())
    this.resizeObserver.observe(this.ui.previewCanvas)
    this.resizeObserver.observe(this.ui.poseOverlay)
  }

  private syncRendererSizeIfNeeded (): void {
    const width = this.ui.previewCanvas.clientWidth || 1
    const height = this.ui.previewCanvas.clientHeight || 1
    const pixelRatio = this.renderer.getPixelRatio()
    const targetWidth = Math.max(1, Math.floor(width * pixelRatio))
    const targetHeight = Math.max(1, Math.floor(height * pixelRatio))

    if (this.ui.previewCanvas.width !== targetWidth || this.ui.previewCanvas.height !== targetHeight) {
      this.handleResize()
    }
  }

  private resizeOverlayCanvas (): void {
    const width = this.ui.poseOverlay.clientWidth || 1
    const height = this.ui.poseOverlay.clientHeight || 1

    if (this.ui.poseOverlay.width !== width || this.ui.poseOverlay.height !== height) {
      this.ui.poseOverlay.width = width
      this.ui.poseOverlay.height = height
    }
  }

  private renderScene (): void {
    this.syncRendererSizeIfNeeded()
    this.renderPreviewFrame()
  }

  private renderPreviewFrame (): void {
    this.orbitControls.update()
    this.renderer.render(this.scene, this.camera)
  }

  private startRenderLoop (): void {
    if (this.previewRenderFrameId !== 0) return

    const tick = (): void => {
      this.renderScene()
      this.previewRenderFrameId = window.requestAnimationFrame(tick)
    }

    tick()
  }

  private getJointName (baseName: BaseJointName): string {
    return `${baseName}_0`
  }

  private parseJointName (jointName: string): { baseName: BaseJointName, characterIndex: number } | null {
    const match = String(jointName || '').match(/^(.+)_(\d+)$/)
    if (match === null) return null

    const baseName = match[1] as BaseJointName
    if (!BASE_JOINT_ORDER.includes(baseName)) return null

    return {
      baseName,
      characterIndex: Number.parseInt(match[2], 10)
    }
  }

  private isKnownJointName (jointName: string): boolean {
    return this.parseJointName(jointName) !== null
  }

  private isUpperBodyOnly (): boolean {
    return this.ui.upperBodyOnly.checked
  }

  private isFocusCropEnabled (): boolean {
    return this.ui.focusCrop.checked
  }

  private setCharacterColor (value: string): void {
    if (this.previewRoot === null) return

    const color = new THREE.Color(value || DEFAULT_COLOR)
    this.previewRoot.traverse(object => {
      if (!(object instanceof THREE.Mesh)) return
      const material = object.material
      if (Array.isArray(material)) return
      if ('color' in material) {
        material.color.copy(color)
      }
    })
    this.previewRoot.userData.characterColor = `#${color.getHexString()}`
  }

  private setStatus (message: string, tone: Tone = 'info'): void {
    this.ui.statusText.dataset.tone = tone
    this.ui.statusText.textContent = message
  }

  private hasUsablePoseLandmarks (landmarks: LandmarkList): boolean {
    if (!this.isUpperBodyOnly()) {
      return this.hasReliablePair(landmarks, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER) &&
        this.hasReliablePair(landmarks, LM.LEFT_HIP, LM.RIGHT_HIP)
    }

    const hasShoulderPair = this.hasReliablePair(landmarks, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
    const hasAnyShoulder = this.hasAnyReliableLandmark(landmarks, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER])
    const hasHeadAnchor = this.hasAnyReliableLandmark(landmarks, [LM.NOSE, LM.LEFT_EAR, LM.RIGHT_EAR])
    const hasArmChain = this.hasReliablePair(landmarks, LM.LEFT_SHOULDER, LM.LEFT_ELBOW) ||
      this.hasReliablePair(landmarks, LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW)

    return hasShoulderPair || (hasAnyShoulder && hasHeadAnchor) || hasArmChain
  }

  private hasReliablePair (landmarks: LandmarkList, firstIndex: number, secondIndex: number): boolean {
    return this.isReliableLandmark(landmarks[firstIndex]) && this.isReliableLandmark(landmarks[secondIndex])
  }

  private hasAnyReliableLandmark (landmarks: LandmarkList, indices: number[]): boolean {
    return indices.some(index => this.isReliableLandmark(landmarks[index]))
  }

  private isReliableLandmark (landmark: Landmark | null | undefined): landmark is Landmark {
    const threshold = this.isUpperBodyOnly() ? UPPER_BODY_LANDMARK_VISIBILITY : DEFAULT_LANDMARK_VISIBILITY
    return landmark !== null && landmark !== undefined && (landmark.visibility ?? 1) >= threshold
  }

  private getPoseSortX (landmarks: LandmarkList): number {
    const coreLandmarks = [
      landmarks[LM.LEFT_SHOULDER],
      landmarks[LM.RIGHT_SHOULDER],
      this.isUpperBodyOnly() ? landmarks[LM.NOSE] : landmarks[LM.LEFT_HIP],
      this.isUpperBodyOnly() ? landmarks[LM.LEFT_EAR] : landmarks[LM.RIGHT_HIP],
      this.isUpperBodyOnly() ? landmarks[LM.RIGHT_EAR] : null
    ]
    const values = coreLandmarks
      .filter(landmark => this.isReliableLandmark(landmark))
      .map(landmark => landmark.x)
      .filter(Number.isFinite)

    if (values.length === 0) return Number.NaN
    return values.reduce((sum, value) => sum + value, 0) / values.length
  }

  private getAveragePoseConfidence (posePackets: PosePacket[]): number {
    if (posePackets.length === 0) return 0
    const total = posePackets.reduce((sum, packet) => sum + this.getPoseConfidence(packet.landmarks), 0)
    return total / posePackets.length
  }

  private getPoseConfidence (landmarks: LandmarkList): number {
    const trackedIndices = this.isUpperBodyOnly()
      ? [LM.NOSE, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_WRIST, LM.RIGHT_WRIST]
      : [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_HIP, LM.RIGHT_HIP, LM.LEFT_KNEE, LM.RIGHT_KNEE]

    const scores = trackedIndices
      .map(index => landmarks[index]?.visibility)
      .filter(score => Number.isFinite(score)) as number[]

    if (scores.length === 0) return 0
    return scores.reduce((sum, score) => sum + score, 0) / scores.length
  }

  private getReliableWorldCenter (world: Array<THREE.Vector3 | null>, landmarks: LandmarkList, indices: number[]): THREE.Vector3 | null {
    const center = new THREE.Vector3()
    let count = 0

    indices.forEach(index => {
      if (!this.isReliableLandmark(landmarks[index]) || world[index] === null) return
      center.add(world[index] as THREE.Vector3)
      count += 1
    })

    return count > 0 ? center.multiplyScalar(1 / count) : null
  }

  private estimateUpperBodyUp (world: Array<THREE.Vector3 | null>, shouldersCenter: THREE.Vector3): THREE.Vector3 | null {
    return this.averageDirection([
      this.directionBetween(shouldersCenter, world[LM.NOSE]),
      this.directionBetween(shouldersCenter, this.midpointVector(world[LM.LEFT_EAR], world[LM.RIGHT_EAR])),
      new THREE.Vector3(0, 1, 0)
    ])
  }

  private landmarkDirection (world: Array<THREE.Vector3 | null>, landmarks: LandmarkList, startIndex: number, endIndex: number): THREE.Vector3 | null {
    if (!this.isReliableLandmark(landmarks[startIndex]) || !this.isReliableLandmark(landmarks[endIndex])) return null
    return this.directionBetween(world[startIndex], world[endIndex])
  }

  private quaternionFromBasis (leftAxis: THREE.Vector3, upAxis: THREE.Vector3): THREE.Quaternion {
    const yAxis = upAxis.clone().normalize()
    let xAxis = leftAxis.clone()
    xAxis.sub(yAxis.clone().multiplyScalar(xAxis.dot(yAxis)))

    if (xAxis.lengthSq() < 1e-8) {
      xAxis = Math.abs(yAxis.y) < 0.95 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1)
      xAxis.sub(yAxis.clone().multiplyScalar(xAxis.dot(yAxis)))
    }

    if (xAxis.lengthSq() < 1e-8) {
      return new THREE.Quaternion()
    }

    xAxis.normalize()
    const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize()
    const correctedXAxis = new THREE.Vector3().crossVectors(yAxis, zAxis).normalize()
    const matrix = new THREE.Matrix4().makeBasis(correctedXAxis, yAxis, zAxis)
    return new THREE.Quaternion().setFromRotationMatrix(matrix)
  }

  private toWorldVector (landmark: Landmark | null | undefined): THREE.Vector3 | null {
    if (landmark === null || landmark === undefined) return null
    return new THREE.Vector3(landmark.x, -landmark.y, -(landmark.z ?? 0))
  }

  private midpointVector (a: THREE.Vector3 | null | undefined, b: THREE.Vector3 | null | undefined): THREE.Vector3 | null {
    if (a === null || a === undefined || b === null || b === undefined) return null
    return a.clone().add(b).multiplyScalar(0.5)
  }

  private midpointLandmark (a: Landmark | null | undefined, b: Landmark | null | undefined): SourcePoint {
    return {
      x: ((a?.x ?? 0) + (b?.x ?? 0)) * 0.5,
      y: ((a?.y ?? 0) + (b?.y ?? 0)) * 0.5
    }
  }

  private directionBetween (start: THREE.Vector3 | null | undefined, end: THREE.Vector3 | null | undefined): THREE.Vector3 | null {
    if (start === null || start === undefined || end === null || end === undefined) return null
    const direction = end.clone().sub(start)
    if (direction.lengthSq() < 1e-8) return null
    return direction.normalize()
  }

  private averageDirection (vectors: Array<THREE.Vector3 | null>): THREE.Vector3 | null {
    const sum = new THREE.Vector3()
    let count = 0

    vectors.forEach(vector => {
      if (vector === null || vector.lengthSq() < 1e-8) return
      sum.add(vector)
      count += 1
    })

    if (count === 0 || sum.lengthSq() < 1e-8) {
      return null
    }

    return sum.normalize()
  }

  private distance2D (a: Landmark | null | undefined, b: Landmark | null | undefined): number {
    if (a === null || a === undefined || b === null || b === undefined) return 0
    return Math.hypot((a.x ?? 0) - (b.x ?? 0), (a.y ?? 0) - (b.y ?? 0))
  }

  private roundTime (value: number): number {
    return Math.round((value + Number.EPSILON) / KEYFRAME_TIME_STEP) * KEYFRAME_TIME_STEP
  }
}

new CaptureApp()
