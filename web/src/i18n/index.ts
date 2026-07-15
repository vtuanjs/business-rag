import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./locales/en.json";

// Single `en` resource bundle for now — more locales are added as sibling
// `locales/<lng>.json` files plus a `resources` entry here, no other call
// site changes (every string goes through `useTranslation`'s `t`).
i18n.use(initReactI18next).init({
  resources: { en: { translation: en } },
  lng: "en",
  fallbackLng: "en",
  interpolation: { escapeValue: false },
});

export default i18n;
