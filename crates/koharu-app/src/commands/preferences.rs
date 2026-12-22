use std::fmt;

use anyhow::Result;
use koharu_pipeline::PipelineConfig;
use koharu_renderer::TypesettingConfig;
use koharu_secrets::ExposeSecret as _;
use koharu_translator::{
    Language, Model, Provider, ProviderConfig, ProvidersConfig, endpoint_secret_key,
    is_endpoint_id,
};
use serde::{Deserialize, Serialize};
use specta::Type;

use super::Error;

#[derive(Clone, Debug, Serialize, Type)]
pub struct Preferences {
    pub pipeline: PipelineConfig,
    pub providers: ProviderPreferences,
    pub typesetting: TypesettingConfig,
    pub languages: Vec<LanguageChoice>,
}

impl Preferences {
    pub(crate) fn load() -> Result<Self> {
        let pipeline = PipelineConfig::load()?;
        let providers = ProvidersConfig::load()?;
        let typesetting = TypesettingConfig::load()?;
        let pipeline = pipeline.read()?;
        let providers = providers.read()?;
        let typesetting = typesetting.read()?;
        Ok(Self {
            pipeline: pipeline.clone(),
            providers: ProviderPreferences::from_config(&providers)?,
            typesetting: typesetting.clone(),
            languages: Language::ALL
                .iter()
                .map(|language| LanguageChoice {
                    tag: language.tag().to_owned(),
                    name: language.to_string(),
                })
                .collect(),
        })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, Type)]
pub struct ProviderPreferences {
    pub entries: Vec<ProviderPreference>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Type)]
pub struct ProviderPreference {
    pub name: String,
    pub config: ProviderConfig,
    pub credential: Option<CredentialInput>,
    /// The API key of each extra endpoint of the OpenAI-compatible provider, by endpoint id.
    /// Empty for every other provider.
    pub endpoint_credentials: Vec<EndpointCredential>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Type)]
pub struct EndpointCredential {
    pub id: String,
    pub credential: CredentialInput,
}

impl ProviderPreferences {
    fn from_config(config: &ProvidersConfig) -> Result<Self> {
        let entries = config
            .entries()
            .into_iter()
            .map(|config| {
                let provider = config.provider();
                let credential = if provider == Provider::Local {
                    None
                } else {
                    let key: &'static str = provider.into();
                    Some(CredentialInput::load(key)?)
                };
                let endpoint_credentials = match &config {
                    ProviderConfig::OpenAiCompatible(settings) => settings
                        .endpoints
                        .iter()
                        .map(|endpoint| {
                            Ok(EndpointCredential {
                                id: endpoint.id.clone(),
                                credential: CredentialInput::load(&endpoint_secret_key(
                                    &endpoint.id,
                                ))?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?,
                    _ => Vec::new(),
                };
                Ok(ProviderPreference {
                    name: provider.name().to_owned(),
                    config,
                    credential,
                    endpoint_credentials,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { entries })
    }

    fn into_config(self) -> Result<ProvidersConfig> {
        let mut configs = Vec::with_capacity(self.entries.len());
        let mut credentials: Vec<(String, CredentialInput)> =
            Vec::with_capacity(self.entries.len().saturating_sub(1));
        for entry in self.entries {
            let provider = entry.config.provider();
            match entry.credential {
                None if provider == Provider::Local => {}
                Some(credential) if provider != Provider::Local => {
                    let key: &'static str = provider.into();
                    credentials.push((key.to_owned(), credential));
                }
                None => anyhow::bail!("missing credential input for {provider}"),
                Some(_) => anyhow::bail!("local translation does not accept credentials"),
            }
            if let ProviderConfig::OpenAiCompatible(settings) = &entry.config {
                let mut seen = std::collections::HashSet::new();
                for endpoint in &settings.endpoints {
                    if !is_endpoint_id(&endpoint.id) {
                        anyhow::bail!(
                            "the id of an OpenAI-compatible endpoint is made of lowercase letters, digits and dashes: {:?}",
                            endpoint.id
                        );
                    }
                    if !seen.insert(endpoint.id.as_str()) {
                        anyhow::bail!("two OpenAI-compatible endpoints share the id {}", endpoint.id);
                    }
                }
                // A secret is saved only for an endpoint that exists.
                for extra in entry.endpoint_credentials {
                    if seen.contains(extra.id.as_str()) {
                        credentials.push((endpoint_secret_key(&extra.id), extra.credential));
                    }
                }
            }
            configs.push(entry.config);
        }
        let config = ProvidersConfig::from_entries(configs)?;
        for (key, credential) in credentials {
            credential.save(&key)?;
        }
        Ok(config)
    }
}

#[derive(Clone, Default, Deserialize, Serialize, Type)]
pub struct CredentialInput {
    pub configured: bool,
    pub value: Option<String>,
    pub clear: bool,
}

impl fmt::Debug for CredentialInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialInput")
            .field("configured", &self.configured)
            .field("value", &self.value.as_ref().map(|_| "[REDACTED]"))
            .field("clear", &self.clear)
            .finish()
    }
}

impl CredentialInput {
    fn load(key: &str) -> Result<Self> {
        Ok(Self {
            configured: koharu_secrets::get(key)?
                .is_some_and(|secret| !secret.expose_secret().trim().is_empty()),
            value: None,
            clear: false,
        })
    }

    fn save(self, key: &str) -> Result<()> {
        if self.clear {
            koharu_secrets::delete(key)?;
        } else if let Some(value) = self.value {
            if value.trim().is_empty() {
                koharu_secrets::delete(key)?;
            } else if let Err(error) = koharu_secrets::set(key, &value.clone().into()) {
                // A machine without a usable credential store (a container, a locked keyring)
                // holds the secret in the environment instead. Saving the very same secret
                // again is not a failure: failing here would also refuse every other setting
                // of the same save.
                let already = koharu_secrets::get(key)?
                    .is_some_and(|current| current.expose_secret().trim() == value.trim());
                if !already {
                    return Err(error.into());
                }
                tracing::warn!(%error, key, "credential store unavailable; using the environment");
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Type)]
pub struct LanguageChoice {
    pub tag: String,
    pub name: String,
}

#[tracing::instrument(
    target = "koharu_metrics",
    name = "preferences_saved",
    skip_all,
    fields(setting = "application")
)]
#[koharu_macros::command]
pub(crate) async fn save_preferences(
    mut pipeline: PipelineConfig,
    providers: ProviderPreferences,
    typesetting: TypesettingConfig,
) -> std::result::Result<Preferences, Error> {
    remember_pipeline_profiles(&mut pipeline);
    let providers = providers.into_config()?;
    let pipeline_config = PipelineConfig::load()?;
    let providers_config = ProvidersConfig::load()?;
    let typesetting_config = TypesettingConfig::load()?;
    {
        let mut current = pipeline_config.write()?;
        *current = pipeline;
        current.save()?;
    }
    {
        let mut current = providers_config.write()?;
        *current = providers;
        current.save()?;
    }
    {
        let mut current = typesetting_config.write()?;
        *current = typesetting;
        current.save()?;
    }
    let preferences = Preferences::load()?;
    tracing::info!(
        target: "koharu_metrics",
        metric = "preference_changed",
        setting = "application",
    );
    Ok(preferences)
}

fn remember_pipeline_profiles(config: &mut PipelineConfig) {
    match &config.detection {
        koharu_pipeline::DetectionModel::KoharuLayoutHighres(settings) => {
            config.processor.koharu_layout_highres = Some(settings.clone());
        }
        koharu_pipeline::DetectionModel::KoharuLayoutRFDetrSeg2XL(settings) => {
            config.processor.koharu_layout_rfdetr_seg_2xl = Some(settings.clone());
        }
    }
    match &config.inpainting {
        koharu_pipeline::InpaintingModel::Flux3Klein(settings) => {
            config.processor.flux3_klein = Some(settings.clone());
        }
        koharu_pipeline::InpaintingModel::QwenImage(settings) => {
            config.processor.qwen_image = Some(settings.clone());
        }
        koharu_pipeline::InpaintingModel::QwenImageUncensored(settings) => {
            config.processor.qwen_image_uncensored = Some(settings.clone());
        }
        koharu_pipeline::InpaintingModel::Ideogram46(settings) => {
            config.processor.ideogram_4_6 = Some(settings.clone());
        }
        koharu_pipeline::InpaintingModel::LaMa {} => {}
    }
}

#[koharu_macros::command]
pub(crate) async fn get_preferences() -> std::result::Result<Preferences, Error> {
    Ok(Preferences::load()?)
}

#[koharu_macros::command]
pub(crate) async fn get_translation_models() -> std::result::Result<Vec<Model>, Error> {
    Ok(koharu_translator::Translator::models().await?)
}
