from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    aws_access_key_id: str = ''
    aws_secret_access_key: str = ''
    aws_session_token: str = ''
    aws_region: str = 'us-east-1'
    bedrock_chat_model: str = 'amazon.nova-lite-v1:0'
    bedrock_embed_model: str = 'amazon.titan-embed-text-v2:0'
    pinecone_api_key: str = ''
    pinecone_index: str = 'enterprise-multi-agent'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'
    database_url: str = ''
    qdrant_url: str = 'http://localhost:6333'
    rius_api_key: str = ''
    rius_service_name: str = 'enterprise-multi-agent'
    rius_capture_content: bool = False
    enable_nemo: bool = True
    # LLM provider: bedrock | openai | openai_compatible | none
    llm_provider: str = 'bedrock'
    openai_api_key: str = ''
    openai_base_url: str = ''
    openai_chat_model: str = ''
    openai_embed_model: str = ''
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')

    
settings=Settings()
