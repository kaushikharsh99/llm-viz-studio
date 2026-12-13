import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/three/') || id.includes('\\node_modules\\three\\')) {
            return 'vendor-three'
          }
          if (id.includes('/node_modules/react/') || id.includes('/node_modules/react-dom/') || id.includes('\\node_modules\\react\\') || id.includes('\\node_modules\\react-dom\\')) {
            return 'vendor-react'
          }
          if (id.includes('/engine/domains/subfamilies/') || id.includes('\\engine\\domains\\subfamilies\\')) {
            const fname = id.split(/[\\/]/).pop() ?? ''
            return fname < 's' ? 'engine-domains-subfamilies-a' : 'engine-domains-subfamilies-b'
          }
          if (id.includes('/engine/domains/') || id.includes('\\engine\\domains\\')) {
            return 'engine-domains'
          }
        },
      },
    },
  },
  server: {
    host: true,
    port: 5173,
  },
  test: {
    environment: 'jsdom',
  },
})
