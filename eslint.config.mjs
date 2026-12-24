// DeepRAG 前端与公开演示站最小 ESLint Flat Config 草案（ESLint v9+）
// 落盘路径建议：D:\文档\ai提问相关\工作\deep-rag\eslint.config.mjs
// 使用方式（零全局安装，按需由本地 devDependencies 或 npx 运行）：
//   npx --no-install eslint frontend/app.js showcase/assets/js/*.js showcase/pm/prd-studio/*.js
//   或在 CI 安装 eslint@^9 globals@^15 后执行。
// 说明：仅启用高信号正确性规则，零风格噪声；适配浏览器原生无打包脚本与 window.SEED_DOCS 全局。

export default [
  {
    // 忽略构建缓存、临时产物与依赖目录
    ignores: [
      '**/node_modules/**',
      '**/dist/**',
      '**/temp/**',
      '**/*.min.js',
    ],
  },
  {
    // 适用范围：DeepRAG 原生前端与 GitHub Pages 公开站 JS（含 prd-studio 种子）
    files: [
      'frontend/**/*.js',
      'showcase/assets/js/**/*.js',
      'showcase/pm/prd-studio/**/*.js',
      'showcase/pm/eval-spec-studio/**/*.js',
    ],
    languageOptions: {
      ecmaVersion: 2022,
      // 各页面以普通 <script> 标签加载，非 ES Module
      sourceType: 'script',
      globals: {
        // 浏览器核心全局（无需额外引入 globals 包）
        window: 'readonly',
        document: 'readonly',
        navigator: 'readonly',
        location: 'readonly',
        history: 'readonly',
        localStorage: 'readonly',
        sessionStorage: 'readonly',
        fetch: 'readonly',
        Headers: 'readonly',
        Request: 'readonly',
        Response: 'readonly',
        AbortController: 'readonly',
        FormData: 'readonly',
        Blob: 'readonly',
        File: 'readonly',
        FileReader: 'readonly',
        URL: 'readonly',
        URLSearchParams: 'readonly',
        TextDecoder: 'readonly',
        TextEncoder: 'readonly',
        console: 'readonly',
        setTimeout: 'readonly',
        clearTimeout: 'readonly',
        setInterval: 'readonly',
        clearInterval: 'readonly',
        requestAnimationFrame: 'readonly',
        cancelAnimationFrame: 'readonly',
        matchMedia: 'readonly',
        getComputedStyle: 'readonly',
        ResizeObserver: 'readonly',
        IntersectionObserver: 'readonly',
        MutationObserver: 'readonly',
        Event: 'readonly',
        CustomEvent: 'readonly',
        HTMLElement: 'readonly',
        Element: 'readonly',
        Node: 'readonly',
        alert: 'readonly',
        confirm: 'readonly',
        prompt: 'readonly',
        // prd-studio 种子文档只读全局（由 seed_docs.js 挂载到 window）
        SEED_DOCS: 'readonly',
        // showcase/index.html 通过 CDN 挂载的可视化全局
        mermaid: 'readonly',
        d3: 'readonly',
        Chart: 'readonly',
      },
    },
    rules: {
      // 正确性硬规则：捕获未定义变量、重复声明、死代码与类型陷阱
      'no-undef': 'error',
      'no-redeclare': 'error',
      'no-unreachable': 'error',
      'no-dupe-keys': 'error',
      'no-duplicate-case': 'error',
      'valid-typeof': 'error',
      'use-isnan': 'error',
      'no-constant-condition': ['error', { checkLoops: false }],
      // 质量与潜在风险：允许下划线前缀占位参数（例如 catch (_e)）
      'no-unused-vars': [
        'warn',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_', caughtErrorsIgnorePattern: '^_' },
      ],
      'eqeqeq': ['warn', 'smart'],
      'no-console': 'warn',
      // 安全基线：禁用动态代码执行与隐式 eval
      'no-eval': 'error',
      'no-implied-eval': 'error',
      'no-new-func': 'error',
    },
  },
  {
    // seed_docs.js 为纯数据声明，放宽部分与数据字典相关的告警
    files: ['showcase/pm/prd-studio/seed_docs.js'],
    rules: {
      'no-unused-vars': 'off',
    },
  },
];
