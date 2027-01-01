using MegaCrit.Sts2.Core.Logging;
namespace LexNinja2.LexNinja2Code
{
    public static class MainFile
    {
        public const string ModId = "LexNinja2";
        public static Logger Logger { get; } = new(ModId, LogType.Generic);
    }
}
namespace LexNinja2.LexNinja2Code.Api
{
    public static class NinjaConfig
    {
        public static bool IsChallengeMode() => false;
    }
}
