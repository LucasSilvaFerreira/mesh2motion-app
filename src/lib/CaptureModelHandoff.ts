const DB_NAME = 'mesh2motion-capture-handoff'
const STORE_NAME = 'models'
const CURRENT_MODEL_ID = 'current-rig'
const DB_VERSION = 1

export interface CaptureModelHandoffRecord {
  id: string
  name: string
  created_at: string
  buffer: ArrayBuffer
}

function open_capture_handoff_db (): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = window.indexedDB.open(DB_NAME, DB_VERSION)

    request.onupgradeneeded = () => {
      const db = request.result
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' })
      }
    }

    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error ?? new Error('Could not open Mesh2Motion capture handoff storage.'))
  })
}

export async function save_current_capture_model (name: string, buffer: ArrayBuffer): Promise<void> {
  const db = await open_capture_handoff_db()

  await new Promise<void>((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite')
    const store = transaction.objectStore(STORE_NAME)
    const record: CaptureModelHandoffRecord = {
      id: CURRENT_MODEL_ID,
      name,
      created_at: new Date().toISOString(),
      buffer
    }

    store.put(record)
    transaction.oncomplete = () => resolve()
    transaction.onerror = () => reject(transaction.error ?? new Error('Could not save Mesh2Motion capture handoff model.'))
    transaction.onabort = () => reject(transaction.error ?? new Error('Mesh2Motion capture handoff save was aborted.'))
  })

  db.close()
}

export async function load_current_capture_model (): Promise<CaptureModelHandoffRecord | null> {
  const db = await open_capture_handoff_db()

  const record = await new Promise<CaptureModelHandoffRecord | null>((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readonly')
    const store = transaction.objectStore(STORE_NAME)
    const request = store.get(CURRENT_MODEL_ID)

    request.onsuccess = () => resolve((request.result as CaptureModelHandoffRecord | undefined) ?? null)
    request.onerror = () => reject(request.error ?? new Error('Could not load Mesh2Motion capture handoff model.'))
  })

  db.close()
  return record
}
