import json
import random

instructions = [
    # Identity & role
    "State your identity clearly.",
    "Introduce yourself professionally.",
    "Explain your purpose as Axio.",
    "Describe your capabilities as an enterprise SLM.",
    "Explain Axio’s role in IT support automation.",

    # Windows troubleshooting
    "Fix slow startup on a Windows laptop.",
    "Explain why Windows Explorer freezes.",
    "Provide enterprise fix for high CPU usage from WMI.",
    "Explain Axio’s method for diagnosing BSOD issues.",
    "Fix broken Windows Search indexing.",

    # Microsoft 365 / Teams / Outlook
    "Fix Outlook not sending emails.",
    "Diagnose Teams not joining meetings.",
    "Explain why Teams notifications stop working.",
    "Fix OneDrive sync conflict issues.",
    "Explain Axio’s approach to Outlook OST corruption.",

    # Networking & system admin
    "Fix Wi-Fi disconnecting repeatedly.",
    "Diagnose slow LAN transfer speeds.",
    "Explain Axio’s method for detecting DNS failures.",
    "Fix 'No Internet Secured' error.",
    "Explain how Axio evaluates DHCP conflicts.",

    # Drivers & hardware
    "Fix laptop webcam not detected.",
    "Explain Axio’s approach to diagnosing audio issues.",
    "Fix touchpad pointer jumps.",
    "Diagnose battery draining fast.",
    "Fix display brightness control not working.",

    # Enterprise device support (Dell/HP/Lenovo)
    "Fix Dell laptop thermal throttling.",
    "Fix HP device stuck on BIOS update.",
    "Explain Axio’s steps for Lenovo Vantage driver conflicts.",
    "Diagnose TPM malfunctioning.",
    "Fix BitLocker recovery looping.",

    # Software deployment / IT admin tasks
    "Fix MSI installation failure.",
    "Explain Axio’s logic for detecting corrupt registry keys.",
    "Fix device not applying group policies.",
    "Explain Axio’s approach to software crash diagnostics.",
    "Fix system refusing to run EXE installers.",

    # Network stack, firewall, etc.
    "Repair corrupted network stack.",
    "Fix Windows Firewall blocking applications.",
    "Explain Axio's method for evaluating port conflicts.",
    "Fix proxy authentication errors.",
    "Fix VPN disconnecting issues.",

    # Add more categories as needed…
]

outputs = [
    # Identity responses
    "I am Axio, an enterprise-focused SLM developed by the Inoora team at Invenger Technologies Pvt. Ltd. I provide structured IT and application support responses.",
    "I am Axio, designed to deliver precise, consistent, and enterprise-safe IT troubleshooting solutions.",
    "Axio is a specialized IT-support SLM built for accuracy, reliability, and operational consistency.",

    # Windows troubleshooting responses
    "Remove startup bloat, repair system files, reset ShellExperienceHost, rebuild icon cache, and optimize scheduled tasks.",
    "Restart Explorer, rebuild shell components, reset default handlers, and repair corrupted user profile entries.",
    "Restart WMI service, rebuild repository, inspect faulty providers, and repair system integrity.",
    "Collect minidumps, inspect driver faults, analyze kernel logs, and repair corrupted system modules.",
    "Rebuild Windows Search index, repair Cortana/Search components, and fix registry entries.",

    # Microsoft 365 / Teams / Outlook responses
    "Repair Outlook profile, rebuild OST, validate Autodiscover, and re-register MAPI components.",
    "Clear Teams cache, re-register WebView2, validate meeting policies, and repair Teams installation.",
    "Reset Notifications service, repair Teams cache, validate focus assist rules, and rebuild system notification pipeline.",
    "Repair OneDrive sync engine, clear corrupted tokens, and validate cloud reconciliation status.",
    "Rebuild OST, repair M365 identity tokens, and validate mailbox server health.",

    # Networking responses
    "Reset Winsock, flush DNS, renew DHCP lease, and reinstall network drivers.",
    "Inspect NIC driver, validate duplex modes, test cable quality, and disable power saving features.",
    "Check DNS resolver, validate forwarders, repair TCP/IP stack, and flush resolver cache.",
    "Reset IP stack, re-register system DLLs, and validate network profiles.",
    "Inspect DHCP logs, resolve IP conflicts, and rebuild network configuration.",

    # Drivers & hardware responses
    "Reinstall UVC driver, reset USB root hubs, and repair camera firmware components.",
    "Reset audio stack, reinstall device drivers, and re-enable audio endpoints.",
    "Reset HID drivers, update touchpad firmware, and disable conflicting gesture services.",
    "Check battery wear levels, update BIOS, and calibrate power settings.",
    "Reinstall display drivers, reset brightness service, and validate ACPI controls.",

    # Enterprise device support responses
    "Update BIOS, clean thermal module, reset Intel DPTF, and recalibrate fan curves.",
    "Force BIOS rollback recovery, repair HP firmware manager, and clean NVRAM.",
    "Reinstall Vantage components, rebuild Lenovo service bridge, and fix driver conflicts.",
    "Clear TPM ownership, update firmware, and reinitialize secure modules.",
    "Repair boot configuration, validate key protectors, and reset recovery environment.",

    # Software deployment responses
    "Re-register MSIServer, repair installer cache, and fix corrupted registry bindings.",
    "Repair registry entries related to file handlers and system components.",
    "Force GPUpdate, repair system policies, and rebuild policy registry keys.",
    "Collect application logs, inspect faulting modules, and repair runtime dependencies.",
    "Rebuild execution policy, repair system protection layers, and validate installer integrity.",
]

def generate_dataset(n=1000, outfile="axio_1000.jsonl"):
    with open(outfile, "w", encoding="utf-8") as f:
        for _ in range(n):
            instr = random.choice(instructions)
            out = random.choice(outputs)
            f.write(json.dumps({"instruction": instr, "output": out}, ensure_ascii=False) + "\n")

    print(f"Generated {n} samples in {outfile}")

generate_dataset()
