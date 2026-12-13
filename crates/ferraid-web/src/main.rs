use clap::Parser;
use ferraid_web::auth::WebCli;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = WebCli::parse();
    ferraid_web::run_cli(cli).await
}
