---
title: "Shortcode Demo"
content_type: concept
weight: 10
min-kubernetes-server-version: v1.30
---

<!-- overview -->
A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs on a {{< glossary_tooltip term_id="node" >}}.
See [the Pod docs](/docs/concepts/workloads/pods/) and ![diagram](/img/x.png).

{{< feature-state for_k8s_version="v1.25" state="stable" >}}

{{< feature-state feature_gate_name="MyGate" >}}

{{< note >}}
Notes keep their content.
{{< /note >}}

{{< caution >}}Careful here.{{< /caution >}}

{{< warning >}}
Danger zone.
{{< /warning >}}

{{< glossary_definition term_id="pod" length="short" prepend="A Pod is" >}}

<!-- body -->
## Examples {#my-examples}

{{% code_sample file="pods/simple.yaml" %}}

{{% code_sample language="yaml" file="/pods/long.yaml" %}}

{{< include "prereqs.md" >}} {{< version-check >}}

### Tabs

{{< tabs name="t" >}}
{{% tab name="Linux" %}}
Use bash on Linux.
{{% /tab %}}
{{< tab name="macOS" codelang="bash" >}}
  brew install kubectl
{{< /tab >}}
{{< tab name="Zsh" include="included/snippet.md" />}}
{{< /tabs >}}

### Versions

Current {{< skew currentVersion >}}, latest {{< skew latestVersion >}}, patch {{< skew currentPatchVersion >}},
previous {{< skew currentVersionAddMinor -1 >}} or {{< skew currentVersionAddMinor -1 "-" >}}, param {{< param "version" >}}.

## Dropped things

{{< mermaid >}}
graph TD; A-->B;
{{< /mermaid >}}

{{< comment >}}secret comment{{< /comment >}}

{{% thirdparty-content %}}

{{< figure src="/x.png" alt="An alt text" caption="A caption" >}}

{{< figure src="/y.png" >}}

{{< highlight yaml "linenos=false" >}}
key: value
{{< /highlight >}}

{{< unknownthing foo="bar" >}}kept inner{{< /unknownthing >}}

## {{% heading "whatsnext" %}}

* Read more.
