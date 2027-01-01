// 只模拟表单需要的页面元素，执行工作台原有的渲染和提交函数。
class Element {
  constructor(tag, text=''){this.tag=tag;this.textContent=text;this.children=[];this.value=''}
  append(child){
    this.children=this.children.filter(x=>x!==child)
    this.children.push(child)
    if(this.tag==='select'&&this.children.length===1)this.value=child.value
  }
  replaceChildren(){this.children=[]}
  contains(child){return this===child||this.children.some(c=>c.contains(child))}
  setAttribute(k,v){this[k]=v}
  find(tag){return this.children.flatMap(c=>[...(c.tag===tag?[c]:[]),...c.find(tag)])}
  querySelector(q){return this.find('div').find(c=>'#'+c.id===q)}
  querySelectorAll(tag){return this.find(tag)}
}
const elements={},$=key=>elements[key]??=new Element('div')
const say=()=>{}
let identity
function el(parent,tag,text=''){
  const node=new Element(tag,text)
  parent.append(node)
  if(tag==='option'&&parent.children.length===1)
    Object.defineProperty(parent,'value',{configurable:true,get(){return this.selected??node.value},set(v){this.selected=v}})
  return node
}
async function checkForms(fixtures){
  const submissions=[]
  for(const payload of fixtures){
    const oid=payload.me.orders[0].单号
    retail.token='simulated'
    retail.api=async(path,body)=>{
      if(path==='proposals'){
        submissions.push({oid,body,decisions:[]})
        return {id:'example',preview:'模拟确认单'}
      }
      if(path==='proposals/example/confirm'){
        submissions.at(-1).decisions.push(body)
        return {message:'模拟回执'}
      }
      if(!Object.hasOwn(payload,path))throw Error('未知接口 '+path)
      return payload[path]
    }
    await retail.refresh()
    const root=$('#orderDesk')
    const specs=[...payload.actions,...payload['actions?order_id='+oid]]
    for(const spec of specs){
      const host=root.querySelector('#operation')
      await root.find('button').find(b=>b.textContent===spec.label).onclick()
      const submit=host.find('button').find(b=>b.textContent==='生成确认单')
      if(!submit)throw Error('未生成表单 '+spec.label)
      const count=submissions.length
      const inputs=host.find('input')
      if(inputs.length&&inputs[0].type!=='checkbox')inputs[0].value=''
      await submit.onclick()
      if(count!==submissions.length)throw Error('必填项缺失时仍提交 '+spec.label)
      for(const node of inputs){
        if(node.type==='checkbox')node.checked=true
        else if(!node.value)node.value='测试'
      }
      for(const pick of host.find('select')){
        const options=pick.children.slice(1)
        pick.value=(options.find(x=>!x.textContent.includes('礼品卡'))||options[0]).value
      }
      await submit.onclick()
      if(submissions.length!==count+1||submissions.at(-1).body.action!==spec.action)throw Error('提交参数不匹配 '+spec.label)
      if($('#proposal').find('button').length!==2)throw Error('确认按钮缺失')
      const quote={id:'example',preview:'模拟确认单'}
      const click=label=>$('#proposal').find('button').find(b=>b.textContent===label).onclick()
      await click('放弃')
      retail.present(quote)
      const old=$('#proposal').find('button')[0]
      retail.present(quote)
      await old.onclick()
      await click('确认执行')
      if(JSON.stringify(submissions.at(-1).decisions)!=='[{"accepted":false},{"accepted":true}]')
        throw Error('确认或放弃请求错误')
    }
  }
  return submissions
}
