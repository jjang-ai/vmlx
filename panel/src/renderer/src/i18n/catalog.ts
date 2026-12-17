export type Locale = 'en' | 'zh' | 'ko' | 'ja' | 'es' | 'ru'

export const LOCALES: readonly Locale[] = ['en', 'zh', 'ko', 'ja', 'es', 'ru']

export const LOCALE_NAMES: Record<Locale, string> = {
  en: 'English',
  zh: '中文',
  ko: '한국어',
  ja: '日本語',
  es: 'Español',
  ru: 'Русский',
}

export const LOCALE_FLAGS: Record<Locale, string> = {
  en: '🇺🇸',
  zh: '🇨🇳',
  ko: '🇰🇷',
  ja: '🇯🇵',
  es: '🇪🇸',
  ru: '🇷🇺',
}
